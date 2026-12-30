from __future__ import annotations

try:
    from _eval_ext_tail_merge_common import (
        _REPO_ROOT,
        Any,
        _make_epsilon_prep,
        _make_synth_dir_quads,
        ext_mod,
        importlib,
        json,
        math,
        np,
    )
    from _eval_ext_tail_merge_mock_eval_runner import _run_mock_eval
except ModuleNotFoundError:
    from tests._eval_ext_tail_merge_common import (
        _REPO_ROOT,
        Any,
        _make_epsilon_prep,
        _make_synth_dir_quads,
        ext_mod,
        importlib,
        json,
        math,
        np,
    )
    from tests._eval_ext_tail_merge_mock_eval_runner import _run_mock_eval


def test_per_direction_quad_pl120_export_and_identities() -> None:
    """Verify exact per-direction AIVAT & raw quad PL120 arrays and algebraic identities."""
    rng = np.random.default_rng(12901)
    nq = 128
    p1, sc1, cv1 = _make_synth_dir_quads(rng, nq, np.array([0.14, 0.04, -0.05, -0.13]))
    p3, sc3, cv3 = _make_synth_dir_quads(rng, nq, np.array([-0.10, -0.03, 0.04, 0.09]))
    combat = ext_mod.EvalCombatCounts(
        kyokus=512, wins=110, tsumos=40, dealins=55, riichis=88, calls=140
    )

    # Confirm backward-compatible 8-tuple return from combine_bidirectional_quads_with_diag.
    comb = ext_mod.combine_bidirectional_quads_with_diag(
        p1, sc1, cv1, p3, sc3, cv3, uma_lambda=8.5, use_aivat=True, indep_directions=True
    )
    assert len(comb) == 8

    cfg_bi = ext_mod.ExtEvalConfig(
        cand_ckpt="__synthetic__",
        opp_type="mortal0308",
        opp_ckpt="__synthetic__",
        games=nq * 8,
        cohort_batch=32,
        seed=91000,
        bidirectional=True,
        use_aivat=True,
    )
    rec = ext_mod.build_eval_json_summary(
        cfg_bi,
        quads_1v3_p=p1,
        quads_1v3_score=sc1,
        quads_1v3_cv=cv1,
        quads_3v1_p=p3,
        quads_3v1_score=sc3,
        quads_3v1_cv=cv3,
        combat_1v3=combat,
        combat_3v1=combat,
        eval_wall_s=1.25,
    )
    assert rec["aivat_applied"] is True

    # JSON round-trip and plain list[float] schema check.
    rec_rt = json.loads(json.dumps(rec))
    for k in (
        "quad_pl120_net",
        "quad_raw_pl120_net",
        "quad_pl120_1v3",
        "quad_raw_pl120_1v3",
        "quad_pl120_3v1_opp",
        "quad_raw_pl120_3v1_opp",
    ):
        arr_l = rec[k]
        assert isinstance(arr_l, list) and len(arr_l) == nq
        assert all(type(x) is float and math.isfinite(x) for x in arr_l)
        assert rec_rt[k] == arr_l

    q1 = np.asarray(rec["quad_pl120_1v3"], dtype=np.float64)
    q3 = np.asarray(rec["quad_pl120_3v1_opp"], dtype=np.float64)
    q_net = np.asarray(rec["quad_pl120_net"], dtype=np.float64)
    q1_raw = np.asarray(rec["quad_raw_pl120_1v3"], dtype=np.float64)
    q3_raw = np.asarray(rec["quad_raw_pl120_3v1_opp"], dtype=np.float64)
    q_net_raw = np.asarray(rec["quad_raw_pl120_net"], dtype=np.float64)

    # Ensure AIVAT actually adjusted both directional vectors.
    assert not np.allclose(q1, q1_raw)
    assert not np.allclose(q3, q3_raw)

    # (a) mean(quad_pl120_1v3) == dir_1v3["arena_pl_raw"] * 120.0 (and exact SE + raw parity).
    assert abs(float(np.mean(q1)) - float(rec["dir_1v3"]["arena_pl_raw"]) * 120.0) < 1.0e-12
    assert (
        abs(
            float(np.std(q1, ddof=1) / math.sqrt(nq))
            - float(rec["dir_1v3"]["arena_pl_raw_se"]) * 120.0
        )
        < 1.0e-12
    )
    assert abs(float(np.mean(q1_raw)) - float(rec["dir_1v3"]["raw_arena_pl_raw"]) * 120.0) < 1.0e-12

    # (b) mean(quad_pl120_3v1_opp) == dir_3v1_opp["arena_pl_raw"] * 120.0 (and exact SE + raw).
    assert abs(float(np.mean(q3)) - float(rec["dir_3v1_opp"]["arena_pl_raw"]) * 120.0) < 1.0e-12
    assert (
        abs(
            float(np.std(q3, ddof=1) / math.sqrt(nq))
            - float(rec["dir_3v1_opp"]["arena_pl_raw_se"]) * 120.0
        )
        < 1.0e-12
    )
    assert (
        abs(float(np.mean(q3_raw)) - float(rec["dir_3v1_opp"]["raw_arena_pl_raw"]) * 120.0)
        < 1.0e-12
    )

    # (c) Exact elementwise bidirectional identity for both AIVAT and raw quad arrays.
    assert float(np.max(np.abs(0.5 * (q1 - q3) - q_net))) < 1.0e-11
    assert float(np.max(np.abs(0.5 * (q1_raw - q3_raw) - q_net_raw))) < 1.0e-11

    # Asymmetric Hotelling circuit breaker: dir_1v3 passes AIVAT while dir_3v1_opp trips bias guard.
    p3_bias, sc3_bias, cv3_bias = _make_synth_dir_quads(
        rng, nq, np.array([-0.10, -0.03, 0.04, 0.09]), cv_bias=1.5
    )
    rec_trip = ext_mod.build_eval_json_summary(
        cfg_bi,
        quads_1v3_p=p1,
        quads_1v3_score=sc1,
        quads_1v3_cv=cv1,
        quads_3v1_p=p3_bias,
        quads_3v1_score=sc3_bias,
        quads_3v1_cv=cv3_bias,
        combat_1v3=combat,
        combat_3v1=combat,
        eval_wall_s=1.25,
    )
    assert rec_trip["aivat_applied"] is False
    assert rec_trip["dir_1v3"]["aivat_applied"] is True
    assert rec_trip["dir_3v1_opp"]["aivat_applied"] is False
    assert (
        abs(
            float(np.mean(rec_trip["quad_pl120_1v3"]))
            - float(rec_trip["dir_1v3"]["arena_pl_raw"]) * 120.0
        )
        < 1.0e-12
    )
    assert (
        abs(
            float(np.mean(rec_trip["quad_pl120_3v1_opp"]))
            - float(rec_trip["dir_3v1_opp"]["arena_pl_raw"]) * 120.0
        )
        < 1.0e-12
    )
    assert (
        float(
            np.max(
                np.abs(
                    0.5
                    * (
                        np.asarray(rec_trip["quad_raw_pl120_1v3"])
                        - np.asarray(rec_trip["quad_raw_pl120_3v1_opp"])
                    )
                    - np.asarray(rec_trip["quad_raw_pl120_net"])
                )
            )
        )
        < 1.0e-11
    )

    # Non-bidirectional mode exports 1v3 arrays (independent list copy) and omits 3v1 arrays.
    cfg_1v3 = ext_mod.ExtEvalConfig(
        cand_ckpt="__synthetic__",
        opp_type="mortal0308",
        opp_ckpt="__synthetic__",
        games=nq * 4,
        cohort_batch=32,
        seed=91000,
        bidirectional=False,
        use_aivat=True,
    )
    rec_1v3 = ext_mod.build_eval_json_summary(
        cfg_1v3,
        quads_1v3_p=p1,
        quads_1v3_score=sc1,
        quads_1v3_cv=cv1,
        quads_3v1_p=np.empty((0, 4), dtype=np.float64),
        quads_3v1_score=np.empty((0,), dtype=np.float64),
        quads_3v1_cv=np.empty((0, ext_mod.AIVAT_CHANNELS), dtype=np.float64),
        combat_1v3=combat,
        combat_3v1=ext_mod.EvalCombatCounts(),
        eval_wall_s=0.5,
    )
    assert rec_1v3["quad_pl120_1v3"] == rec_1v3["quad_pl120_net"]
    assert rec_1v3["quad_pl120_1v3"] is not rec_1v3["quad_pl120_net"]
    assert rec_1v3["quad_raw_pl120_1v3"] == rec_1v3["quad_raw_pl120_net"]
    assert "quad_pl120_3v1_opp" not in rec_1v3
    assert "quad_raw_pl120_3v1_opp" not in rec_1v3

    # Empty quads emit no quad_* arrays.
    rec_empty = ext_mod.build_eval_json_summary(
        cfg_1v3,
        quads_1v3_p=np.empty((0, 4), dtype=np.float64),
        quads_1v3_score=np.empty((0,), dtype=np.float64),
        quads_1v3_cv=np.empty((0, ext_mod.AIVAT_CHANNELS), dtype=np.float64),
        quads_3v1_p=np.empty((0, 4), dtype=np.float64),
        quads_3v1_score=np.empty((0,), dtype=np.float64),
        quads_3v1_cv=np.empty((0, ext_mod.AIVAT_CHANNELS), dtype=np.float64),
        combat_1v3=ext_mod.EvalCombatCounts(),
        combat_3v1=ext_mod.EvalCombatCounts(),
        eval_wall_s=0.1,
    )
    for k in (
        "quad_pl120_net",
        "quad_raw_pl120_net",
        "quad_pl120_1v3",
        "quad_raw_pl120_1v3",
        "quad_pl120_3v1_opp",
        "quad_raw_pl120_3v1_opp",
    ):
        assert k not in rec_empty


def test_per_direction_quad_pl120_report8_gate_integration() -> None:
    """End-to-end Report #8 gate integration: paired directional flags + paired SE reduction."""
    r8_path = _REPO_ROOT / "v8/infra/run_v8_correlated_vs_indep_league_tpu.py"
    spec = importlib.util.spec_from_file_location("_test_r8_corr_vs_indep", str(r8_path))
    assert spec is not None and spec.loader is not None
    r8_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r8_mod)

    rng = np.random.default_rng(12902)
    nq = 128
    bots = ("mortal0308", "epsilon760", "hydra711")
    combat = ext_mod.EvalCombatCounts(
        kyokus=512, wins=110, tsumos=40, dealins=55, riichis=88, calls=140
    )

    indep_recs: dict[str, dict[str, Any]] = {}
    corr_recs: dict[str, dict[str, Any]] = {}
    for bot in bots:
        # Large matched-seed difficulty component shared by indep & corr quads.
        z1 = rng.normal(0.0, 0.55, size=nq)
        shared_1 = np.column_stack((z1, 0.3 * z1, -0.3 * z1, -z1))
        z3 = rng.normal(0.0, 0.55, size=nq)
        shared_3 = np.column_stack((z3, 0.3 * z3, -0.3 * z3, -z3))

        cv1 = rng.normal(0.0, 1.0, size=(nq, ext_mod.AIVAT_CHANNELS))
        cv1 -= np.mean(cv1, axis=0, keepdims=True)
        cv3 = rng.normal(0.0, 1.0, size=(nq, ext_mod.AIVAT_CHANNELS))
        cv3 -= np.mean(cv3, axis=0, keepdims=True)

        # Treatment (corr) improves 1v3 (candidate +bias) and 3v1 (lone opp -bias).
        p1_i, sc1_i, cv1_i = _make_synth_dir_quads(
            rng,
            nq,
            np.array([0.00, 0.00, 0.00, 0.00]),
            shared_seed_effect=shared_1,
            cv_override=cv1,
        )
        p3_i, sc3_i, cv3_i = _make_synth_dir_quads(
            rng,
            nq,
            np.array([0.00, 0.00, 0.00, 0.00]),
            shared_seed_effect=shared_3,
            cv_override=cv3,
        )
        p1_c, sc1_c, cv1_c = _make_synth_dir_quads(
            rng,
            nq,
            np.array([0.05, 0.01, -0.01, -0.05]),
            shared_seed_effect=shared_1,
            cv_override=cv1,
        )
        p3_c, sc3_c, cv3_c = _make_synth_dir_quads(
            rng,
            nq,
            np.array([-0.04, -0.01, 0.01, 0.04]),
            shared_seed_effect=shared_3,
            cv_override=cv3,
        )

        cfg = ext_mod.ExtEvalConfig(
            cand_ckpt="__synthetic__",
            opp_type="v71" if bot == "hydra711" else bot,
            opp_ckpt="__synthetic__",
            games=nq * 8,
            cohort_batch=32,
            seed=91000,
            bidirectional=True,
            use_aivat=True,
        )
        rec_i = ext_mod.build_eval_json_summary(
            cfg,
            quads_1v3_p=p1_i,
            quads_1v3_score=sc1_i,
            quads_1v3_cv=cv1_i,
            quads_3v1_p=p3_i,
            quads_3v1_score=sc3_i,
            quads_3v1_cv=cv3_i,
            combat_1v3=combat,
            combat_3v1=combat,
            eval_wall_s=1.0,
        )
        rec_c = ext_mod.build_eval_json_summary(
            cfg,
            quads_1v3_p=p1_c,
            quads_1v3_score=sc1_c,
            quads_1v3_cv=cv1_c,
            quads_3v1_p=p3_c,
            quads_3v1_score=sc3_c,
            quads_3v1_cv=cv3_c,
            combat_1v3=combat,
            combat_3v1=combat,
            eval_wall_s=1.0,
        )
        # Round-trip through JSON exactly as evaluate_report8_gate consumes disk files.
        indep_recs[bot] = json.loads(json.dumps(rec_i))
        corr_recs[bot] = json.loads(json.dumps(rec_c))

    def _strip_quads(recs: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        drop = {"quad_pl120_net", "quad_pl120_1v3", "quad_pl120_3v1_opp"}
        return {b: {k: v for k, v in r.items() if k not in drop} for b, r in recs.items()}

    gate_paired = r8_mod.evaluate_report8_gate(indep_recs, corr_recs, solo_share=0.25)
    gate_unpaired = r8_mod.evaluate_report8_gate(
        _strip_quads(indep_recs), _strip_quads(corr_recs), solo_share=0.25
    )

    assert gate_paired["complete"] is True
    assert gate_unpaired["complete"] is True
    assert gate_paired["verdict"] == "PROMOTE_CORRELATED_LEAGUE"

    for bot in bots:
        pb = gate_paired["per_bot"][bot]
        ub = gate_unpaired["per_bot"][bot]
        assert pb["paired_1v3"] is True
        assert pb["paired_3v1"] is True
        assert pb["paired_pooled"] is True
        assert ub["paired_1v3"] is False
        assert ub["paired_3v1"] is False
        assert ub["paired_pooled"] is False

        # Identical point estimates; dramatic paired SE reduction on correlated quads.
        assert pb["delta_1v3"] == ub["delta_1v3"] and pb["delta_1v3"] > 0.0
        assert pb["delta_3v1"] == ub["delta_3v1"] and pb["delta_3v1"] > 0.0
        assert pb["delta_pooled"] == ub["delta_pooled"] and pb["delta_pooled"] > 0.0
        assert pb["se_1v3"] < 0.3 * ub["se_1v3"]
        assert pb["se_3v1"] < 0.3 * ub["se_3v1"]
        assert pb["se_pooled"] < 0.3 * ub["se_pooled"]

        # Exact manual paired SE check for 1v3, 3v1_opp, and net.
        for qk, sek in (
            ("quad_pl120_1v3", "se_1v3"),
            ("quad_pl120_3v1_opp", "se_3v1"),
            ("quad_pl120_net", "se_pooled"),
        ):
            diff = np.asarray(corr_recs[bot][qk]) - np.asarray(indep_recs[bot][qk])
            exp_se = float(np.std(diff, ddof=1) / math.sqrt(nq))
            assert pb[sek] == round(exp_se, 3)

    assert gate_paired["se_strong2_1v3"] < 0.3 * gate_unpaired["se_strong2_1v3"]
    assert gate_paired["se_pooled_3bot"] < 0.3 * gate_unpaired["se_pooled_3bot"]
    assert gate_paired["lcb90_strong2_1v3"] > gate_unpaired["lcb90_strong2_1v3"]


def test_epsilon760_search_lockstep_hero_merge_and_unmerged_opp_parity() -> None:
    """Epsilon-760 search merges Hero in lockstep, keeps Opp unmerged (0 new shapes), bit-exact."""
    buckets = (32, 64, 128, 256, 384, 512, 576, 1024)

    # Scenario 1: realistic 1024-per-cohort search with:
    # - tick 0: n_hero=500+500=1000 <= 1024, n_opp=524+524=1048 > 1024 (unmerged opp stays <= 1024,
    #   so Hero MUST stay merged!)
    # - tick 1: transient n_hero=530+530=1060 > 1024 spike -> unmerged fallback, automatic resume!
    # - tick 2: empty-hero on cohort 0 + empty-opp on cohort 1 edge tick inside lockstep
    # - ticks 3..5: merged lockstep until cohort 1 finishes early at tick 4, then clean single drain
    def _prep_eps_1024(cohort: int, tick: int) -> dict[str, Any]:
        if tick == 0:
            nh, no, bs = 500, 524, 576
        elif tick == 1:
            nh, no, bs = 530, 470, 576
        elif tick == 2:
            nh = 0 if cohort == 0 else 400
            no = 400 if cohort == 0 else 0
            bs = 512
        else:
            nh, no, bs = 450, 450, 512
        return _make_epsilon_prep(
            cohort,
            tick,
            b_s=bs,
            n_alive=1024,
            n_hero=nh,
            n_opp=no,
            ev_m=112,
            tr_m=96,
            act_m=48,
        )

    res_search = _run_mock_eval(
        opp_type="epsilon760",
        cohort_batch=1024,
        nn_buckets=buckets,
        prep_fn=_prep_eps_1024,
        selector_mode="merged",
        max_ticks_by_cohort=(6, 4),
    )
    res_unm_ref = _run_mock_eval(
        opp_type="epsilon760",
        cohort_batch=1024,
        nn_buckets=buckets,
        prep_fn=_prep_eps_1024,
        selector_mode="single_only",
        max_ticks_by_cohort=(6, 4),
    )

    # 100% bit-exact per-cohort actions across every tick including early cohort-1 completion.
    assert res_search["per_cohort"] == res_unm_ref["per_cohort"]
    mrg_hero_calls = len(res_search["merged_hero_calls"]) + len(res_search["single_hero_calls"])
    unm_hero_calls = len(res_unm_ref["single_hero_calls"])
    assert len(res_search["merged_hero_calls"]) >= 3
    assert mrg_hero_calls < unm_hero_calls
    assert all(h0 + h1 <= 1024 for h0, h1 in res_search["merged_hero_calls"])
    # Tick 0 (n_opp=524+524=1048 > 1024) MUST merge Hero while keeping opp unmerged!
    assert (500, 500) in res_search["merged_hero_calls"]
    # Epsilon opp stays strictly unmerged: exact same launch count and 0 new opp shapes!
    assert len(res_search["opp_launch_sizes"]) == len(res_unm_ref["opp_launch_sizes"])
    assert sorted(res_search["opp_launch_sizes"]) == sorted(res_unm_ref["opp_launch_sizes"])
    assert set(res_search["opp_shapes"]) == set(res_unm_ref["opp_shapes"])
    assert res_search["pool_epsilon_force_max_bucket"] is True
    assert all(b == (64, 256, 512, 1024) for b in res_search["seen_init_opp_buckets"])
    assert all(b == (64, 256, 512, 1024) for b in res_search["seen_step_opp_buckets"])

    # 0-ply Epsilon AND single-only selector MUST remain 100% unchanged (no lockstep, no fmb).
    res_0ply = _run_mock_eval(
        opp_type="epsilon760",
        cohort_batch=1024,
        nn_buckets=buckets,
        prep_fn=_prep_eps_1024,
        selector_mode="none",
        max_ticks_by_cohort=(6, 4),
    )
    assert res_0ply["per_cohort"] == res_unm_ref["per_cohort"]
    assert res_0ply["merged_hero_calls"] == []
    assert len(res_0ply["zero_ply_hero_batches"]) == unm_hero_calls
    assert res_0ply["pool_epsilon_force_max_bucket"] is False
    assert res_unm_ref["pool_epsilon_force_max_bucket"] is False
    assert all(b == buckets for b in res_0ply["seen_init_opp_buckets"])
    assert all(b == buckets for b in res_0ply["seen_step_opp_buckets"])
    assert all(b == buckets for b in res_unm_ref["seen_init_opp_buckets"])

    # Scenario 2: tick-0 transient n_hero spike + split straggler opp batch inside lockstep.
    def _prep_eps_tick0_spike_and_split(cohort: int, tick: int) -> dict[str, Any]:
        nh = 20 if tick == 0 else 4
        return _make_epsilon_prep(
            cohort,
            tick,
            b_s=32,
            n_alive=10,
            n_hero=nh,
            n_opp=6,
            ev_m=64 if tick == 2 else 112,
            tr_m=64 if tick == 2 else 96,
            act_m=48,
            n_strag=2 if tick == 2 else 0,
        )

    res_split_m = _run_mock_eval(
        opp_type="epsilon760",
        cohort_batch=32,
        nn_buckets=(8, 16, 32),
        prep_fn=_prep_eps_tick0_spike_and_split,
        selector_mode="merged",
        max_ticks_by_cohort=(5, 4),
    )
    res_split_ref = _run_mock_eval(
        opp_type="epsilon760",
        cohort_batch=32,
        nn_buckets=(8, 16, 32),
        prep_fn=_prep_eps_tick0_spike_and_split,
        selector_mode="single_only",
        max_ticks_by_cohort=(5, 4),
    )
    assert res_split_m["per_cohort"] == res_split_ref["per_cohort"]
    assert len(res_split_m["merged_hero_calls"]) >= 3
    assert all(h0 + h1 <= 32 for h0, h1 in res_split_m["merged_hero_calls"])
    assert len(res_split_m["opp_launch_sizes"]) == len(res_split_ref["opp_launch_sizes"])
    assert set(res_split_m["opp_shapes"]) == set(res_split_ref["opp_shapes"])
