from __future__ import annotations

try:
    from _blind_fork_eval_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        DESC_COL_PRIMARY_RED,
        KIND_DISCARD,
        Any,
        Path,
        _load_config_override,
        _pack_phys_seat,
        build_arg_parser,
        compute_stage0_settlement_and_reversal_metrics,
        main,
        math,
        np,
        pytest,
        run_diagnose_gap,
        sys,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._blind_fork_eval_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        DESC_COL_PRIMARY_RED,
        KIND_DISCARD,
        Any,
        Path,
        _load_config_override,
        _pack_phys_seat,
        build_arg_parser,
        compute_stage0_settlement_and_reversal_metrics,
        main,
        math,
        np,
        pytest,
        run_diagnose_gap,
        sys,
    )


def test_wave27a_stage0_settlement_decomposition_and_report2_reversal_counterexample() -> None:
    """Verify Stage-0 MSE/bias decomposition, Report #2 §4 (4,000 vs 650 pts) 100% reversal, & CLI."""
    # Synthetic Report #2 §4 counterexample:
    # Threatened root with 2 live shortlisted discards:
    #   Tile A (face 4): LOWER binary Ron prob (0.25 vs 0.325) but HUGE expected/true loss (4,000 pts, V_GRP loss 0.40)
    #   Tile B (face 5): HIGHER binary Ron prob (0.325 vs 0.25) but TINY expected/true loss (650 pts, V_GRP loss 0.065)
    g_cnt = 2
    p_true = np.zeros((g_cnt, 34), dtype=np.float32)
    s_pts_true = np.zeros((g_cnt, 34), dtype=np.float32)
    du_true = np.zeros((g_cnt, 34), dtype=np.float32)
    p_worlds = np.zeros((g_cnt, 34), dtype=np.float32)
    s_pts_worlds = np.zeros((g_cnt, 34), dtype=np.float32)
    du_worlds = np.zeros((g_cnt, 34), dtype=np.float32)
    b2_d = np.zeros((g_cnt, 3, 34), dtype=np.float32)
    desc = np.full((g_cnt, 32, 16), -1, dtype=np.int8)
    cands: list[np.ndarray] = []

    for g in range(g_cnt):
        desc[g, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_DISCARD,
            4,
            0,
        ]
        desc[g, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_DISCARD,
            5,
            0,
        ]
        cands.append(np.array([0, 1], dtype=np.int32))
        # Tile A (face 4): true deal-in = 4,000 pts (V_GRP -0.40), worlds p=0.25, E[S|Ron]=16,000 -> D=4,000
        p_true[g, 4], s_pts_true[g, 4], du_true[g, 4] = 1.0, 4000.0, -0.40
        p_worlds[g, 4], s_pts_worlds[g, 4], du_worlds[g, 4] = 0.25, 16000.0, -0.40
        b2_d[g, 0, 4] = 0.25
        # Tile B (face 5): true deal-in = 650 pts (V_GRP -0.065), worlds p=0.325, E[S|Ron]=2,000 -> D=650
        p_true[g, 5], s_pts_true[g, 5], du_true[g, 5] = 1.0, 650.0, -0.065
        p_worlds[g, 5], s_pts_worlds[g, 5], du_worlds[g, 5] = 0.325, 2000.0, -0.065
        b2_d[g, 0, 5] = 0.325

    res = compute_stage0_settlement_and_reversal_metrics(
        p_true_34=p_true,
        s_pts_true_34=s_pts_true,
        du_true_34=du_true,
        p_worlds_34=p_worlds,
        s_pts_worlds_34=s_pts_worlds,
        du_worlds_34=du_worlds,
        desc_bk=desc,
        cand_slots=cands,
        is_threat=np.ones(g_cnt, dtype=bool),
        b2_danger_probs=b2_d,
    )
    rv = res["reversals"]
    assert rv["n_threat_roots_ge2"] == 2
    # Binary p_worlds and b2_danger BOTH pick tile A (0.25 < 0.325) -> 100% reversal detected!
    assert math.isclose(rv["true_vgrp_vs_p_worlds"]["reversal_rate"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(rv["true_vgrp_vs_b2_danger"]["reversal_rate"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(rv["true_pts_vs_p_worlds"]["reversal_rate"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(rv["worlds_pts_vs_p_worlds"]["reversal_rate"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(rv["worlds_vgrp_vs_p_worlds"]["reversal_rate"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(rv["true_pts_vs_p_worlds"]["mean_regret"], 3350.0, abs_tol=1.0e-6)
    assert math.isclose(rv["true_vgrp_vs_p_worlds"]["mean_regret"], 0.335, abs_tol=1.0e-6)
    # Settlement-weighted worlds_vgrp & worlds_pts pick tile B (650 < 4000) -> 0% reversal, 0 regret!
    assert math.isclose(rv["true_vgrp_vs_worlds_vgrp"]["reversal_rate"], 0.0, abs_tol=1.0e-12)
    assert math.isclose(rv["true_pts_vs_worlds_pts"]["reversal_rate"], 0.0, abs_tol=1.0e-12)
    assert math.isclose(rv["true_pts_vs_worlds_pts"]["mean_regret"], 0.0, abs_tol=1.0e-12)

    # Exact 3-way MSE decomposition and 2-way mean-bias identities on heterogeneous synthetic data.
    rng = np.random.default_rng(2704)
    n_g = 20
    p_t2 = rng.binomial(1, 0.25, size=(n_g, 34)).astype(np.float64)
    s_t2 = np.where(p_t2 > 0.5, rng.choice([1300.0, 3900.0, 8000.0, 12000.0], size=(n_g, 34)), 0.0)
    du_t2 = -p_t2 * (s_t2 / 10000.0)
    p_w2 = rng.uniform(0.0, 0.5, size=(n_g, 34))
    s_w2 = rng.uniform(1500.0, 9000.0, size=(n_g, 34))
    du_w2 = -p_w2 * (s_w2 / 10000.0)
    desc2 = np.full((n_g, 32, 16), -1, dtype=np.int8)
    desc2[:, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 4, 1]
    desc2[:, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_DISCARD,
        10,
        0,
    ]
    cands2 = [np.array([0, 1], dtype=np.int32) for _ in range(n_g)]
    du_t_r5 = np.full((n_g, 3), -0.5, dtype=np.float64) * p_t2[:, [4, 13, 22]]
    du_w_r5 = np.full((n_g, 3), -0.4, dtype=np.float64) * p_w2[:, [4, 13, 22]]
    res2 = compute_stage0_settlement_and_reversal_metrics(
        p_true_34=p_t2,
        s_pts_true_34=s_t2,
        du_true_34=du_t2,
        p_worlds_34=p_w2,
        s_pts_worlds_34=s_w2,
        du_worlds_34=du_w2,
        desc_bk=desc2,
        cand_slots=cands2,
        is_threat=np.ones(n_g, dtype=bool),
        du_true_red5_3=du_t_r5,
        du_worlds_red5_3=du_w_r5,
    )
    for k_m in ("pts", "vgrp"):
        m = res2[k_m]
        assert math.isclose(
            m["mse_binary_ron"] + m["mse_severity"] + m["mse_wait_value_cross"],
            m["mse_total"],
            rel_tol=1.0e-10,
            abs_tol=1.0e-12,
        )
        assert math.isclose(
            m["bias_from_ron_prob"] + m["bias_from_cond_sev"],
            m["mean_true"] - m["mean_pred"],
            rel_tol=1.0e-10,
            abs_tol=1.0e-12,
        )
        assert math.isclose(
            m["cond_sev_bias"],
            m["cond_sev_true"] - m["cond_sev_worlds"],
            rel_tol=1.0e-10,
            abs_tol=1.0e-12,
        )

    # Verify diagnose-gap CLI argparse and forbidden seed guard (81000 / 91000).
    ap = build_arg_parser()
    a_gap = ap.parse_args(
        [
            "diagnose-gap",
            "--bank",
            "b.npz",
            "--cand-ckpt",
            "c.st",
            "--config",
            '{"k_worlds": 64, "dep_phys_gamma": [0.1, -0.1, 0.2, 0.0, 0.3, 0.1]}',
            "--run-telescopic",
        ]
    )
    assert a_gap.cmd == "diagnose-gap"
    assert a_gap.run_telescopic is True
    assert a_gap.seed == 95002
    assert _load_config_override(a_gap.config)["k_worlds"] == 64
    for bad_seed in (81000, 91000):
        with pytest.raises(ValueError, match="forbidden"):
            main(
                [
                    "diagnose-gap",
                    "--bank",
                    "b.npz",
                    "--cand-ckpt",
                    "c.st",
                    "--seed",
                    str(bad_seed),
                ]
            )


def test_wave27a_diagnose_gap_stage0_and_telescopic_end_to_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """End-to-end mocked Stage-0 + Stage-1 telescopic smoke for run_diagnose_gap."""
    import types

    import hydra3_v8.blind_fork_eval as bfe

    n_roots = 4
    bank_p = tmp_path / "gap_bank.npz"
    desc = np.full((n_roots, 32, 16), -1, dtype=np.int8)
    desc[:, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 4, 0]
    desc[:, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 5, 0]
    pt = np.zeros((n_roots, 3, 4), dtype=np.uint32)
    pt[:, 0] = _pack_phys_seat([4], [4], opp_riichi=False, dora_red=4)
    w_true = np.full((n_roots, 4, 37), 7, dtype=np.uint8)
    np.savez(
        bank_p,
        state_bytes=np.zeros((n_roots, 8), dtype=np.uint8),
        tok_pub=np.zeros((n_roots, 39, 128), dtype=np.uint16),
        events_u32=np.zeros((n_roots, 72), dtype=np.uint32),
        event_lens=np.zeros((n_roots,), dtype=np.int32),
        desc_bk=desc,
        legal_counts=np.full((n_roots,), 2, dtype=np.int32),
        cand_actions=np.tile(np.array([10, 20] + [0] * 30, dtype=np.int32), (n_roots, 1)),
        w_true=w_true,
        w_true_valid=np.ones((n_roots,), dtype=np.uint8),
        phys_true=pt,
        match_cluster_id=np.array([1, 1, 2, 2], dtype=np.int64),
        margin=np.array([0.3, 0.4, 0.5, 0.6], dtype=np.float32),
        is_threat=np.ones((n_roots,), dtype=np.uint8),
        opp_riichi=np.zeros((n_roots, 3), dtype=np.uint8),
        stratum_id=np.zeros((n_roots,), dtype=np.uint8),
        stratum_seen_cnt=np.array([40, 10, 50], dtype=np.int64),
        stratum_kept_cnt=np.array([4, 0, 0], dtype=np.int64),
        meta_json=np.asarray('{"margin_thr": 2.0}'),
    )
    champ = str(tmp_path / "champ.st")

    class _MockMext:
        def extract_true_worlds_batch(self, sb_list: list[bytes]) -> dict[str, Any]:
            g = len(sb_list)
            return {
                "worlds_4x37": np.full((g, 1, 4, 37), 7, dtype=np.uint8),
                "world_valid": np.ones((g, 1), dtype=np.uint8),
            }

        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            w = np.zeros((g, K, 4, 37), dtype=np.uint8)
            w[:, 0] = 7
            return {
                "worlds_4x37": w,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_list: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            g, k = len(sb_list), int(worlds.shape[1])
            out = np.zeros((g, k, 3, 4), dtype=np.uint32)
            for r in range(g):
                for j in range(k):
                    if int(worlds[r, j, 0, 0]) == 7:
                        out[r, j, 0] = _pack_phys_seat([4], [4], opp_riichi=False, dora_red=4)
            return out

        def inject_worlds_priv_extra_and_dealin_batch(
            self,
            _sp: Any,
            sb_list: list[bytes],
            worlds: np.ndarray,
            *_a: Any,
            compute_dealin: bool = True,
            compute_ron_util: bool = True,
            encode_priv_extra: bool = True,
            **_kw: Any,
        ) -> dict[str, Any]:
            assert compute_dealin is True
            assert compute_ron_util is True
            assert encode_priv_extra is False
            g = len(sb_list)
            is_true_call = int(worlds.shape[1]) == 1
            di = np.zeros((g, 34), dtype=np.float32)
            pts = np.zeros((g, 34), dtype=np.float32)
            du = np.zeros((g, 34), dtype=np.float32)
            dur5 = np.zeros((g, 3), dtype=np.float32)
            if is_true_call:
                di[:, 4], pts[:, 4], du[:, 4] = 1.0, 4000.0, -0.40
                di[:, 5], pts[:, 5], du[:, 5] = 1.0, 650.0, -0.065
            else:
                di[:, 4], pts[:, 4], du[:, 4] = 0.25, 16000.0, -0.40
                di[:, 5], pts[:, 5], du[:, 5] = 0.325, 2000.0, -0.065
            return {
                "deal_in_prob": di,
                "expected_ron_pts": pts,
                "ron_util_delta": du,
                "ron_util_delta_red5": dur5,
            }

    class _FakeMod:
        def __init__(self) -> None:
            self.portfolio_cfgs = ("c0",)
            self.portfolio_infs = (None,)
            self.jits_by_cfg: dict[str, dict[Any, Any]] = {"c0": {}}
            self.pub_splits: dict[int, tuple[int, int]] = {}
            self.rollout_buckets = (16,)
            self.wave_cap = 16
            self.sharding = None
            self.infonce_jit = None
            self.infonce_params = None
            self.infonce_use_physics = False
            self.is_cpu = True
            self.hero_meta: dict[str, str] = {}
            self.infonce_meta = None
            self.hero_fwd_p: dict[str, Any] = {}
            self.b2_is_nwm = False
            self.root_jit = None
            self.sb_actor_jit = None

    class _FakeSP:
        def load_vgrp(self, _p: str) -> None:
            return None

    class _FakeEng:
        def __init__(self, cfg: Any, mext: Any) -> None:
            self.cfg = cfg
            self.mext = mext

        def _sample_hard_worlds(
            self, sb_c: list[bytes], *_a: Any, **_kw: Any
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if self.cfg.oracle_belief:
                tw = self.mext.extract_true_worlds_batch(sb_c)
                w = np.broadcast_to(tw["worlds_4x37"], (len(sb_c), self.cfg.k_worlds, 4, 37)).copy()
                wv = np.ones((len(sb_c), self.cfg.k_worlds), dtype=np.uint8)
                return w, wv, wv.astype(np.float64)
            sw = self.mext.sample_conserved_worlds_b1_b2_batch(None, sb_c, K=self.cfg.k_worlds)
            wv = sw["world_valid"]
            return sw["worlds_4x37"], wv, wv.astype(np.float64)

        def _run_stage_rollouts(
            self,
            _sb: Any,
            worlds_st: np.ndarray,
            _wv: Any,
            rcp: list[np.ndarray],
            rca: list[np.ndarray],
            ws: int,
            we: int,
            _seed: int,
            q_acc: list[np.ndarray],
        ) -> None:
            for g, (cp, ca) in enumerate(zip(rcp, rca)):
                for p_i, a_id in zip(cp.tolist(), ca.tolist()):
                    # World value 7 punishes action 10 (-0.40) vs action 20 (-0.05); world 0 favors 10.
                    is_w7 = worlds_st[g, :, 0, 0] == 7
                    if int(a_id) == 10:
                        q_acc[g][p_i, ws:we] = np.where(is_w7, -0.40, 0.20)
                    else:
                        q_acc[g][p_i, ws:we] = np.where(is_w7, -0.05, 0.00)

        def close(self) -> None:
            return None

    fake_pkg = types.ModuleType("hydra3_tpu")
    fake_cfg = types.ModuleType("hydra3_tpu.config")
    fake_cfg.payoff_vector = lambda _m="arena": np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)  # type: ignore[attr-defined]
    fake_ext_pkg = types.ModuleType("hydra3_tpu.ext")
    fake_ext_mod = types.ModuleType("hydra3_tpu.ext.eval_ext_tpu")
    fake_ext_mod.atomic_write_json = lambda _p, _d: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hydra3_tpu", fake_pkg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.config", fake_cfg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext", fake_ext_pkg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext.eval_ext_tpu", fake_ext_mod)

    mext_mock = _MockMext()
    monkeypatch.setattr(bfe, "_tpu_ext", lambda: mext_mock)
    monkeypatch.setattr(bfe.rt, "resolve_vgrp_ckpt_path", lambda _p: Path("vgrp.bin"))
    monkeypatch.setattr(bfe.rt, "load_tpu_search_models", lambda **_kw: _FakeMod())
    monkeypatch.setattr(bfe.rt, "create_belief_search_pool", lambda *_a, **_kw: _FakeSP())
    monkeypatch.setattr(
        bfe,
        "_run_root_actor_batched",
        lambda *_a, **_kw: {
            "action_logits": np.tile(
                np.array([0.6, 0.5] + [-9.0] * 30, dtype=np.float32), (n_roots, 1)
            ),
            "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            "b2_danger_probs": np.full((n_roots, 3, 34), 0.2, dtype=np.float32),
        },
    )
    monkeypatch.setattr(bfe, "_make_engine", lambda cfg, mext, *_a, **_kw: _FakeEng(cfg, mext))

    ap = build_arg_parser()
    a_gap = ap.parse_args(
        [
            "diagnose-gap",
            "--bank",
            str(bank_p),
            "--cand-ckpt",
            champ,
            "--config",
            '{"k_worlds": 4}',
            "--k-eval",
            "2",
            "--run-telescopic",
        ]
    )
    out = run_diagnose_gap(a_gap)
    assert out["stage0_all"]["reversals"]["true_vgrp_vs_p_worlds"]["reversal_rate"] == 1.0
    s1 = out["stage1_telescopic"]
    assert s1 is not None
    assert set(s1["rungs"].keys()) == {
        "M0_base",
        "M1_tenpai_non_rii",
        "M2_lr_shortlist",
        "M3_lr_shortlist_value",
        "M4_oracle",
    }
    # M0 picks action 10 (mostly world 0); M1 conditions on non-Riichi tenpai -> world 7 -> switches to 20 (+0.35 * 120 = +42.0)!
    dc = s1["ladder"]["Delta_c_tenpai_non_rii"]["bank_mixture"]["all"]
    dt = s1["ladder"]["Delta_total_base_to_oracle"]["bank_mixture"]["all"]
    assert math.isclose(dc["paired_decision_utility_delta"], 42.0, abs_tol=1.0e-9)
    assert math.isclose(dt["paired_decision_utility_delta"], 42.0, abs_tol=1.0e-9)
    assert math.isclose(s1["telescopic_sum_bank_mixture_all"], 42.0, abs_tol=1.0e-9)
    assert math.isclose(s1["telescopic_err_bank_mixture_all"], 0.0, abs_tol=1.0e-12)
