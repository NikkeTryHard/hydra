from __future__ import annotations

try:
    from _eval_ext_tail_merge_common import Any, V72ModelConfig, ext_mod, np, patch, types
except ModuleNotFoundError:
    from tests._eval_ext_tail_merge_common import Any, V72ModelConfig, ext_mod, np, patch, types


def _run_hard_accum_sim(
    *,
    opp_type: str,
    cohort_scripts: list[list[list[tuple[str, bool, int]]]],
    cohort_batch: int = 16,
    nn_buckets: tuple[int, ...] = (8, 16),
    flush_threshold: int = 5,
    hard_accum_enabled: bool = True,
    legacy_selector: bool = False,
    omit_flush_method: bool = False,
    enable_p2: bool = False,
    with_replay_logger: bool = False,
    max_ticks: int = 0,
    spike_hero_on_step: dict[tuple[int, int], int] | None = None,
) -> dict[str, Any]:
    """Run `evaluate_ext_tpu` on a stateful pause/unpause mock pool enforcing C++ invariants."""
    tiny_cfg = V72ModelConfig.from_preset("5m", is_priv_qcritic=False, wire_version=6)
    n_cohorts = len(cohort_scripts)
    max_bucket = int(nn_buckets[-1])
    total_games_cfg = 4

    allow_pause_true_calls = 0
    allow_pause_kw_passed = 0
    unpause_calls: list[tuple[int, list[int], list[int]]] = []
    event_log: list[tuple[str, int, int]] = []
    max_paused_observed = 0
    n_paused_on_unmerged_call: list[int] = []
    step_counts = [0] * n_cohorts
    accum_call_sizes: list[int] = []
    accum_force_flushes: list[bool] = []
    exit_flush_calls = 0
    paused_total = 0
    flushed_waves = 0
    baseline_hard_waves = 0
    per_game_actions: list[list[list[tuple[int, str, int]]]] = [
        [[] for _ in cohort_scripts[c]] for c in range(n_cohorts)
    ]

    class _StatefulAccumPool:
        def __init__(self) -> None:
            self.batch_per_cohort = int(cohort_batch)
            self.num_cohorts = int(n_cohorts)
            self.packed_mortal = True
            self.epsilon_force_max_bucket = False
            self.turn_idx: list[list[int]] = []
            self.paused: list[list[bool]] = []
            self.pending_unpause_act: list[dict[int, int]] = []
            self.cur_hero_lanes: list[list[int]] = []
            self.cur_opp_lanes: list[list[int]] = []
            self.last_p2_slots: list[list[int]] = []
            self.reset_ext_eval()

        def reset_ext_eval(self, **_kw: Any) -> None:
            self.turn_idx = [[0 for _ in cohort_scripts[c]] for c in range(n_cohorts)]
            self.paused = [[False for _ in cohort_scripts[c]] for c in range(n_cohorts)]
            self.pending_unpause_act = [{} for _ in range(n_cohorts)]
            self.cur_hero_lanes = [[] for _ in range(n_cohorts)]
            self.cur_opp_lanes = [[] for _ in range(n_cohorts)]
            self.last_p2_slots = [[] for _ in range(n_cohorts)]

        def n_paused_of(self, cohort: int) -> int:
            return sum(1 for p in self.paused[cohort] if p)

        def unpause_lanes_with_actions(
            self, cohort_idx: int, lanes_i32: np.ndarray, mahcu_actions_i32: np.ndarray
        ) -> None:
            c = int(cohort_idx)
            lanes_l = np.asarray(lanes_i32, dtype=np.int32).reshape(-1).tolist()
            acts_l = np.asarray(mahcu_actions_i32, dtype=np.int32).reshape(-1).tolist()
            assert len(lanes_l) == len(acts_l)
            unpause_calls.append((c, lanes_l, acts_l))
            event_log.append(("unpause", c, self.n_paused_of(c)))
            for g, a in zip(lanes_l, acts_l):
                assert self.paused[c][g], f"Unpausing non-paused lane c={c}, g={g}"
                assert g not in self.cur_hero_lanes[c], f"Paused lane leaked into hero_nn: {g}"
                self.paused[c][g] = False
                self.pending_unpause_act[c][g] = int(a)

        def _build_prep(self, cohort: int) -> dict[str, Any]:
            nonlocal max_paused_observed
            scripts = cohort_scripts[cohort]
            alive_lanes = [g for g, sc in enumerate(scripts) if self.turn_idx[cohort][g] < len(sc)]
            n_alive = len(alive_lanes)
            n_paused = self.n_paused_of(cohort)
            max_paused_observed = max(max_paused_observed, n_paused)
            if n_alive == 0:
                assert n_paused == 0, f"cohort_done with n_paused={n_paused}"
                self.cur_hero_lanes[cohort] = []
                self.cur_opp_lanes[cohort] = []
                return {"cohort_done": True, "n_alive": 0, "n_paused": 0, "n_hero": 0, "n_opp": 0}

            h_lanes: list[int] = []
            o_lanes: list[int] = []
            for g in alive_lanes:
                if self.paused[cohort][g]:
                    continue
                kind, _is_hard, _val = scripts[g][self.turn_idx[cohort][g]]
                if kind == "hero":
                    h_lanes.append(g)
                else:
                    o_lanes.append(g)
            self.cur_hero_lanes[cohort] = h_lanes
            self.cur_opp_lanes[cohort] = o_lanes

            extra_h = (
                int(spike_hero_on_step.get((cohort, step_counts[cohort]), 0))
                if spike_hero_on_step is not None
                else 0
            )
            n_h_real = len(h_lanes)
            n_h_rep = n_h_real + extra_h
            n_o = len(o_lanes)
            b_s = max(max_bucket, n_h_rep, n_o, 1)

            tok = np.zeros((b_s, 39, 128), dtype=np.uint16)
            for slot, g in enumerate(h_lanes):
                _k, is_hard, val = scripts[g][self.turn_idx[cohort][g]]
                tok[slot, 0, 0] = np.uint16(val & 0xFFFF)
                tok[slot, 0, 1] = np.uint16(1 if is_hard else 0)
            for slot in range(n_h_real, n_h_rep):
                tok[slot, 0, 0] = np.uint16(1)
                tok[slot, 0, 1] = np.uint16(0)

            h_nn_arr = np.full((n_h_rep,), -1, dtype=np.int32)
            for slot, g in enumerate(h_lanes):
                h_nn_arr[slot] = np.int32(g)

            prep: dict[str, Any] = {
                "cohort_done": False,
                "n_alive": int(n_alive),
                "n_paused": int(n_paused),
                "n_hero": int(n_h_rep),
                "n_opp": int(n_o),
                "b_hero": int(b_s),
                "b_opp": int(b_s),
                "hero_nn_lanes": h_nn_arr,
                "hero_tok_pad128_u16": tok,
                "hero_events_u32": np.zeros((b_s, 72), dtype=np.uint32),
                "hero_event_lens": np.zeros((b_s,), dtype=np.int32),
                "hero_desc_bk": np.full((b_s, 32, 16), -1, dtype=np.int8),
                "hero_legal_counts": np.full((b_s,), 4, dtype=np.int32),
            }
            if n_o > 0:
                if opp_type == "mortal0308":
                    ob = np.zeros((b_s, 34, 15), dtype=np.uint32)
                    oc = np.zeros((b_s, 34, 14), dtype=np.float32)
                    for slot, g in enumerate(o_lanes):
                        _k, _h, val = scripts[g][self.turn_idx[cohort][g]]
                        ob[slot, 0, 0] = np.uint32(val)
                    prep["opp_obs_bin"] = ob
                    prep["opp_obs_cont"] = oc
                    prep["opp_mask46"] = np.ones((b_s, 46), dtype=np.uint8)
                else:
                    rc = np.zeros((b_s, 21), dtype=np.int32)
                    for slot, g in enumerate(o_lanes):
                        _k, _h, val = scripts[g][self.turn_idx[cohort][g]]
                        rc[slot, 0] = np.int32(val)
                    rel_attr = np.zeros((b_s, 39 + 112, 9), dtype=np.int16)
                    rel_attr[:, 0, 2] = 113
                    prep["opp_batch"] = {
                        "round_cat": rc,
                        "event_cat": np.zeros((b_s, 112, 12), dtype=np.int32),
                        "event_scalar": np.zeros((b_s, 112, 1), dtype=np.float32),
                        "n_events": np.full((b_s,), 112, dtype=np.int32),
                        "rel_attr": rel_attr,
                        "trans_cat": np.zeros((b_s, 96, 18), dtype=np.int32),
                        "action_col": np.zeros((b_s, 48, 6), dtype=np.int32),
                        "n_actions": np.full((b_s,), 14, dtype=np.int32),
                    }
            return prep

        def prepare_cohort_initial(self, cohort: int, _hb: Any, _ob: Any) -> dict[str, Any]:
            return self._build_prep(cohort)

        def check_mortal_pass2(self, cohort: int, opp_act: np.ndarray, _p2b: Any) -> dict[str, Any]:
            event_log.append(("check_p2", int(cohort), self.n_paused_of(int(cohort))))
            if enable_p2 and opp_act.size > 0:
                p2_slots = [i for i in range(int(opp_act.size)) if (int(opp_act[i]) % 2) == 1]
                if p2_slots:
                    n_p2 = len(p2_slots)
                    self.last_p2_slots[cohort] = p2_slots
                    b_p2 = max(8, n_p2)
                    ob = np.zeros((b_p2, 34, 15), dtype=np.uint32)
                    oc = np.zeros((b_p2, 34, 14), dtype=np.float32)
                    for idx_p2, slot in enumerate(p2_slots):
                        ob[idx_p2, 0, 0] = np.uint32(int(opp_act[slot]) + 17 * (cohort + 1))
                    return {
                        "n_pass2": n_p2,
                        "b_pass2": b_p2,
                        "obs_bin": ob,
                        "obs_cont": oc,
                        "mask46": np.ones((b_p2, 46), dtype=np.uint8),
                    }
            self.last_p2_slots[cohort] = []
            return {"n_pass2": 0, "b_pass2": 0}

        def _step_impl(
            self,
            cohort: int,
            h: np.ndarray | None,
            o: np.ndarray | None,
            p2: np.ndarray | None,
            allow_pause_neg1: bool,
        ) -> dict[str, Any]:
            nonlocal allow_pause_true_calls
            event_log.append(("step", int(cohort), self.n_paused_of(int(cohort))))
            if allow_pause_neg1:
                allow_pause_true_calls += 1
            h_lanes = list(self.cur_hero_lanes[cohort])
            o_lanes = list(self.cur_opp_lanes[cohort])

            # Strictly mirror C++ ExtEvalPool null-pointer guards.
            if h_lanes:
                assert h is not None and int(np.asarray(h).size) >= len(h_lanes), (
                    f"C++ contract violation: h is None/short for n_hero={len(h_lanes)}"
                )
                h_arr = np.asarray(h, dtype=np.int32).reshape(-1)
                for slot, g in enumerate(h_lanes):
                    act = int(h_arr[slot])
                    if act == -1:
                        assert allow_pause_neg1, (
                            f"C++ contract violation: -1 passed with allow_pause_neg1=False (c={cohort}, g={g})"
                        )
                        self.paused[cohort][g] = True
                    else:
                        t_i = self.turn_idx[cohort][g]
                        per_game_actions[cohort][g].append((t_i, "hero", act))
                        self.turn_idx[cohort][g] = t_i + 1

            if o_lanes:
                assert o is not None and int(np.asarray(o).size) >= len(o_lanes), (
                    f"C++ contract violation: o is None/short for n_opp={len(o_lanes)}"
                )
                o_arr = np.asarray(o, dtype=np.int32).reshape(-1)
                p2_slots = list(self.last_p2_slots[cohort])
                self.last_p2_slots[cohort] = []
                p2_by_slot: dict[int, int] = {}
                if p2_slots:
                    assert p2 is not None and int(np.asarray(p2).size) >= len(p2_slots), (
                        f"C++ contract violation: p2 is None/short for n_p2={len(p2_slots)}"
                    )
                    p2_arr = np.asarray(p2, dtype=np.int32).reshape(-1)
                    for idx_p2, slot in enumerate(p2_slots):
                        p2_by_slot[slot] = int(p2_arr[idx_p2])
                for slot, g in enumerate(o_lanes):
                    act = int(o_arr[slot])
                    if slot in p2_by_slot:
                        act = act * 100 + p2_by_slot[slot]
                    t_i = self.turn_idx[cohort][g]
                    per_game_actions[cohort][g].append((t_i, "opp", act))
                    self.turn_idx[cohort][g] = t_i + 1
            else:
                self.last_p2_slots[cohort] = []

            # Commit any lanes unpaused via `unpause_lanes_with_actions` right before this step.
            unp_map = self.pending_unpause_act[cohort]
            if unp_map:
                for g, act in sorted(unp_map.items()):
                    t_i = self.turn_idx[cohort][g]
                    per_game_actions[cohort][g].append((t_i, "hero", int(act)))
                    self.turn_idx[cohort][g] = t_i + 1
                self.pending_unpause_act[cohort] = {}

            step_counts[cohort] += 1
            return self._build_prep(cohort)

        def step_and_prepare_mortal(
            self,
            c: int,
            h: Any,
            o: Any,
            p2: Any,
            _hb: Any,
            _ob: Any,
            **kw: Any,
        ) -> dict[str, Any]:
            nonlocal allow_pause_kw_passed
            if "allow_pause_neg1" in kw:
                allow_pause_kw_passed += 1
            return self._step_impl(c, h, o, p2, bool(kw.get("allow_pause_neg1", False)))

        def step_and_prepare_epsilon(
            self,
            c: int,
            h: Any,
            o: Any,
            _hb: Any,
            _ob: Any,
            **kw: Any,
        ) -> dict[str, Any]:
            nonlocal allow_pause_kw_passed
            if "allow_pause_neg1" in kw:
                allow_pause_kw_passed += 1
            return self._step_impl(c, h, o, None, bool(kw.get("allow_pause_neg1", False)))

        def get_finished_quad_aivat_and_combat(self) -> dict[str, Any]:
            return {
                "quads_1v3_p": np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
                "quads_1v3_score": np.array([35000.0], dtype=np.float64),
                "quads_1v3_cv": np.zeros((1, 20), dtype=np.float64),
                "quads_3v1_p": np.empty((0, 4), dtype=np.float64),
                "quads_3v1_score": np.empty((0,), dtype=np.float64),
                "quads_3v1_cv": np.zeros((0, 20), dtype=np.float64),
                "combat_1v3": np.zeros((15,), dtype=np.int64),
                "combat_3v1": np.zeros((15,), dtype=np.int64),
                "games_finished": total_games_cfg,
                "games_timed_out": 0,
            }

    mock_pool = _StatefulAccumPool()

    class _SimOppAdapter:
        def __init__(self) -> None:
            self.opp_type = opp_type
            self.use_pallas = False
            self.use_packed_mortal = True
            self.opp_wire_version = 6
            self.opp_v72_cfg = None

        def warmup_buckets(self, _b: Any, _p2b: Any) -> None:
            return None

        def stage_to_device(self, prep: dict[str, Any], _is_cpu: bool) -> np.ndarray | None:
            n_o = int(prep.get("n_opp", 0))
            if n_o <= 0:
                return None
            if opp_type == "mortal0308":
                return (np.asarray(prep["opp_obs_bin"])[:, 0, 0] % 46).astype(np.int32)
            return (np.asarray(prep["opp_batch"]["round_cat"])[:, 0] % 48).astype(np.int32)

        def launch_staged(self, staged: np.ndarray | None) -> np.ndarray | None:
            return staged

        def put_and_launch(self, prep: dict[str, Any], is_cpu: bool) -> np.ndarray | None:
            return self.launch_staged(self.stage_to_device(prep, is_cpu))

        def launch_mortal_p2(self, p2: dict[str, Any], _is_cpu: bool) -> np.ndarray:
            return (np.asarray(p2["obs_bin"])[:, 0, 0] % 46).astype(np.int32)

    def _eval_hero_prep_immediate(prep: dict[str, Any]) -> tuple[np.ndarray, int]:
        nh = int(prep["n_hero"])
        tok = np.asarray(prep["hero_tok_pad128_u16"])
        out = np.zeros((nh,), dtype=np.int32)
        n_hard = 0
        for i in range(nh):
            val = int(tok[i, 0, 0])
            is_h = int(tok[i, 0, 1]) != 0
            if is_h:
                out[i] = (val % 4) + 10
                n_hard += 1
            else:
                out[i] = val % 4
        return out, n_hard

    class _BaseMergedSelector:
        def __call__(self, cohort: int, prep: dict[str, Any]) -> np.ndarray:
            nonlocal baseline_hard_waves
            n_p_now = mock_pool.n_paused_of(cohort)
            n_paused_on_unmerged_call.append(n_p_now)
            event_log.append(("hero_call", int(cohort), n_p_now))
            acts, n_h = _eval_hero_prep_immediate(prep)
            if n_h > 0:
                baseline_hard_waves += 1
            return acts

        def select_merged_cohort_actions(
            self, cohort_preps: list[tuple[int, dict[str, Any]]]
        ) -> list[np.ndarray]:
            nonlocal baseline_hard_waves
            res: list[np.ndarray] = []
            any_hard = False
            for _c, prep in cohort_preps:
                acts, n_h = _eval_hero_prep_immediate(prep)
                if n_h > 0:
                    any_hard = True
                res.append(acts)
            if any_hard:
                baseline_hard_waves += 1
            return res

    class _AccumSelector(_BaseMergedSelector):
        def __init__(self) -> None:
            self.hard_root_accum_enabled = bool(hard_accum_enabled)
            self.pending: dict[int, list[tuple[int, int]]] = {}

        def _drain_pending(self) -> dict[int, tuple[np.ndarray, np.ndarray]]:
            out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for c_i, items in list(self.pending.items()):
                if items:
                    lanes = np.array([g for g, _a in items], dtype=np.int32)
                    acts = np.array([a for _g, a in items], dtype=np.int32)
                    out[c_i] = (lanes, acts)
            self.pending.clear()
            return out

        def step_or_accumulate_merged(
            self,
            cohort_preps: list[tuple[int, dict[str, Any]]],
            *,
            force_flush: bool = False,
            allow_pause: bool = True,
        ) -> tuple[list[np.ndarray], dict[int, tuple[np.ndarray, np.ndarray]]]:
            nonlocal paused_total, flushed_waves
            accum_call_sizes.append(len(cohort_preps))
            accum_force_flushes.append(bool(force_flush))

            new_hard_count = 0
            for _c, prep in cohort_preps:
                nh = int(prep.get("n_hero", 0))
                tok = np.asarray(prep["hero_tok_pad128_u16"])
                for i in range(nh):
                    if int(tok[i, 0, 1]) != 0:
                        new_hard_count += 1
            cur_pend = sum(len(v) for v in self.pending.values())
            should_flush = (
                bool(force_flush)
                or (not bool(allow_pause))
                or ((cur_pend + new_hard_count) >= int(flush_threshold))
            )

            h_acts_list: list[np.ndarray] = []
            unpause_by_cohort: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            if should_flush:
                if cur_pend > 0 or new_hard_count > 0:
                    flushed_waves += 1
                unpause_by_cohort = self._drain_pending()
                for _c, prep in cohort_preps:
                    acts, _nh = _eval_hero_prep_immediate(prep)
                    h_acts_list.append(acts)
            else:
                for c_idx, prep in cohort_preps:
                    nh = int(prep.get("n_hero", 0))
                    tok = np.asarray(prep["hero_tok_pad128_u16"])
                    lanes = np.asarray(prep["hero_nn_lanes"], dtype=np.int32)
                    out = np.zeros((nh,), dtype=np.int32)
                    for i in range(nh):
                        val = int(tok[i, 0, 0])
                        is_h = int(tok[i, 0, 1]) != 0
                        if is_h:
                            out[i] = -1
                            self.pending.setdefault(int(c_idx), []).append(
                                (int(lanes[i]), (val % 4) + 10)
                            )
                            paused_total += 1
                        else:
                            out[i] = val % 4
                    h_acts_list.append(out)
            return h_acts_list, unpause_by_cohort

        def flush_pending_hard_actions(self) -> dict[int, tuple[np.ndarray, np.ndarray]]:
            nonlocal exit_flush_calls, flushed_waves
            exit_flush_calls += 1
            event_log.append(
                ("exit_flush", -1, sum(mock_pool.n_paused_of(c) for c in range(n_cohorts)))
            )
            cur_pend = sum(len(v) for v in self.pending.values())
            if cur_pend > 0:
                flushed_waves += 1
            return self._drain_pending()

    class _NoFlushAccumSelector(_BaseMergedSelector):
        """Malformed selector with `step_or_accumulate_merged` but missing exit flush method."""

        def __init__(self) -> None:
            self.hard_root_accum_enabled = True

        def step_or_accumulate_merged(
            self,
            cohort_preps: list[tuple[int, dict[str, Any]]],
            *,
            force_flush: bool = False,
            allow_pause: bool = True,
        ) -> tuple[list[np.ndarray], dict[int, tuple[np.ndarray, np.ndarray]]]:
            del cohort_preps, force_flush, allow_pause
            raise AssertionError(
                "use_hard_accum must stay disabled without flush_pending_hard_actions"
            )

    class _DummyReplayLogger:
        def __init__(self, **_kw: Any) -> None:
            self.finalized = False
            self.num_tracked = 0

        def on_cohort_prepared(self, *_a: Any, **_kw: Any) -> None:
            return None

        def on_hero_actions(self, *_a: Any, **_kw: Any) -> None:
            return None

        def clear_pending_hero_slots(self, *_a: Any, **_kw: Any) -> None:
            return None

        def has_pending_hero_slots(self, *_a: Any, **_kw: Any) -> bool:
            return False

        def finalize(self, **_kw: Any) -> None:
            self.finalized = True

    selector: Any = (
        _BaseMergedSelector()
        if legacy_selector
        else (_NoFlushAccumSelector() if omit_flush_method else _AccumSelector())
    )
    cfg_e = ext_mod.ExtEvalConfig(
        cand_ckpt="c.st",
        cand_arch="5m",
        opp_type=opp_type,
        opp_ckpt="",
        games=total_games_cfg,
        cohort_batch=cohort_batch,
        nn_buckets=nn_buckets,
        p2_buckets=(8, 16),
        bidirectional=False,
        use_aivat=False,
        warmup_on_cpu=False,
        max_ticks=max_ticks,
        dump_replays_out="dummy_replay.jsonl" if with_replay_logger else "",
        dump_replays_games=1 if with_replay_logger else 0,
    )
    mock_dev = types.SimpleNamespace(platform="cpu", device_kind="cpu")
    replay_ctx = (
        patch.object(ext_mod, "ReplayLogger", _DummyReplayLogger)
        if with_replay_logger
        else patch.object(ext_mod, "ReplayLogger", ext_mod.ReplayLogger)
    )
    with (
        patch.object(ext_mod, "_resolve_v72_cfg_from_ckpt", return_value=tiny_cfg),
        patch.object(ext_mod, "_load_v72_infer_params", return_value=(tiny_cfg, {"tag": 0})),
        patch.object(ext_mod, "_make_v72_greedy_jit", return_value=lambda *_a, **_kw: None),
        patch.object(ext_mod, "make_kernel_ops", return_value=({}, {})),
        patch.object(ext_mod.jax, "jit", side_effect=lambda fn, **_kw: fn),
        patch.object(ext_mod.jax, "device_put", side_effect=lambda x, *_a, **_kw: x),
        patch.object(ext_mod.jax, "device_get", side_effect=lambda x: x),
        patch.object(ext_mod.jax, "block_until_ready", side_effect=lambda x: x),
        patch.object(ext_mod.jax.sharding, "SingleDeviceSharding", side_effect=lambda d: d),
        replay_ctx,
    ):
        summary = ext_mod.evaluate_ext_tpu(
            cfg_e,
            pool=mock_pool,
            opp_adapter_override=_SimOppAdapter(),
            device=mock_dev,
            hero_action_selector=selector,
        )

    final_n_paused = [mock_pool.n_paused_of(c) for c in range(n_cohorts)]
    return {
        "summary": summary,
        "per_game_actions": per_game_actions,
        "final_n_paused": final_n_paused,
        "max_paused_observed": max_paused_observed,
        "allow_pause_true_calls": allow_pause_true_calls,
        "allow_pause_kw_passed": allow_pause_kw_passed,
        "unpause_calls": unpause_calls,
        "event_log": event_log,
        "n_paused_on_unmerged_call": n_paused_on_unmerged_call,
        "step_counts": step_counts,
        "accum_call_sizes": accum_call_sizes,
        "accum_force_flushes": accum_force_flushes,
        "exit_flush_calls": exit_flush_calls,
        "paused_total": paused_total,
        "flushed_waves": flushed_waves,
        "baseline_hard_waves": baseline_hard_waves,
    }
