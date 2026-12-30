from __future__ import annotations

try:
    from _eval_ext_tail_merge_common import Any, _make_epsilon_prep, _make_mortal_prep, ext_mod
    from _eval_ext_tail_merge_hard_accum_sim import _run_hard_accum_sim
    from _eval_ext_tail_merge_mock_eval_runner import _run_mock_eval
except ModuleNotFoundError:
    from tests._eval_ext_tail_merge_common import (
        Any,
        _make_epsilon_prep,
        _make_mortal_prep,
        ext_mod,
    )
    from tests._eval_ext_tail_merge_hard_accum_sim import _run_hard_accum_sim
    from tests._eval_ext_tail_merge_mock_eval_runner import _run_mock_eval


def test_epsilon760_search_cold_warmup_cut_vs_zero_ply() -> None:
    """Search mode cuts Epsilon cold warmup 24 -> 4 compiles while 0-ply stays 24 compiles."""
    # Direct helper checks across cohort sizes (including extra 1152 hero bucket).
    assert ext_mod._resolve_eps_search_opp_buckets(
        (32, 64, 128, 256, 384, 512, 576, 1024), 1024
    ) == (64, 256, 512, 1024)
    assert ext_mod._resolve_eps_search_opp_buckets(
        (32, 64, 128, 256, 384, 512, 576, 1024, 1152), 1024
    ) == (64, 256, 512, 1024)
    assert ext_mod._resolve_eps_search_opp_buckets(
        (32, 64, 128, 256, 384, 512, 576, 1024, 2048), 2048
    ) == (64, 256, 512, 1024, 2048)
    assert ext_mod._resolve_eps_search_opp_buckets((32, 64, 128, 256, 384, 512), 512) == (
        64,
        256,
        512,
    )
    assert ext_mod._resolve_eps_search_opp_buckets((8, 16, 32), 32) == (8, 16, 32)

    assert ext_mod._resolve_eps_warmup_plan((64, 256, 512, 1024), force_max_bucket=True) == (
        (64, 256, 512, 1024),
        ((112, 96, 48),),
    )
    assert ext_mod._resolve_eps_warmup_plan(
        (32, 64, 128, 256, 384, 512, 576, 1024), force_max_bucket=False
    ) == (
        (32, 64, 128, 256, 384, 512, 576, 1024),
        ((32, 48, 48), (64, 64, 48), (112, 96, 48)),
    )

    def _prep_warm(cohort: int, tick: int) -> dict[str, Any]:
        return _make_epsilon_prep(cohort, tick, b_s=64, n_alive=32, n_hero=12, n_opp=12)

    # 1) Search mode (merged selector, cohort_batch=1024, default buckets): 4 warmup compiles!
    res_search = _run_mock_eval(
        opp_type="epsilon760",
        cohort_batch=1024,
        nn_buckets=(),
        prep_fn=_prep_warm,
        selector_mode="merged",
        max_ticks_by_cohort=(3, 3),
        warmup_on_cpu=True,
        use_patched_adapter=True,
    )
    assert res_search["pool_epsilon_force_max_bucket"] is True
    assert res_search["eps_warmup_shapes"] == [
        (64, 112, 96, 48),
        (256, 112, 96, 48),
        (512, 112, 96, 48),
        (1024, 112, 96, 48),
    ]

    # 2) 0-ply mode (cohort_batch=1024, default buckets): 24 warmup compiles (100% unchanged)!
    res_0ply = _run_mock_eval(
        opp_type="epsilon760",
        cohort_batch=1024,
        nn_buckets=(),
        prep_fn=_prep_warm,
        selector_mode="none",
        max_ticks_by_cohort=(3, 3),
        warmup_on_cpu=True,
        use_patched_adapter=True,
    )
    assert res_0ply["pool_epsilon_force_max_bucket"] is False
    expected_0ply = [
        (bi, ev, tr, act)
        for bi in (32, 64, 128, 256, 384, 512, 576, 1024)
        for ev, tr, act in ((32, 48, 48), (64, 64, 48), (112, 96, 48))
    ]
    assert res_0ply["eps_warmup_shapes"] == expected_0ply

    # 3) Legacy pool without `epsilon_force_max_bucket`: fail-safe 4 x 3 = 12 warmup compiles.
    res_legacy = _run_mock_eval(
        opp_type="epsilon760",
        cohort_batch=1024,
        nn_buckets=(),
        prep_fn=_prep_warm,
        selector_mode="merged",
        max_ticks_by_cohort=(3, 3),
        warmup_on_cpu=True,
        use_patched_adapter=True,
        has_eps_force_max_bucket=False,
    )
    assert res_legacy["pool_epsilon_force_max_bucket"] is None
    assert len(res_legacy["eps_warmup_shapes"]) == 12


def test_search_merged_opp_1152_headroom_and_hero_bucket_alignment() -> None:
    """Default search Mortal adds internal 1152 opp headroom while keeping hero_buckets aligned."""
    # `default_nn_buckets` stays aligned with `search_v8_tpu.py` `hero_buckets` (no XLA mismatch).
    assert ext_mod.default_nn_buckets(1024, "mortal0308") == (
        32,
        64,
        128,
        256,
        384,
        512,
        640,
        1024,
    )
    assert ext_mod.default_nn_buckets(1024, "v72") == (32, 64, 128, 256, 384, 512, 576, 1024)

    base_m = ext_mod.default_nn_buckets(1024, "mortal0308")
    assert ext_mod._resolve_merged_opp_buckets(
        base_m,
        1024,
        "mortal0308",
        has_merged_hero_selector=True,
        explicit_nn_buckets=False,
        has_opp_adapter_override=False,
    ) == (*base_m, 1152)
    assert (
        ext_mod._resolve_merged_opp_buckets(
            base_m,
            1024,
            "mortal0308",
            has_merged_hero_selector=False,
            explicit_nn_buckets=False,
            has_opp_adapter_override=False,
        )
        == base_m
    )
    assert (
        ext_mod._resolve_merged_opp_buckets(
            base_m,
            1024,
            "mortal0308",
            has_merged_hero_selector=True,
            explicit_nn_buckets=True,
            has_opp_adapter_override=False,
        )
        == base_m
    )
    assert (
        ext_mod._resolve_merged_opp_buckets(
            base_m,
            1024,
            "epsilon760",
            has_merged_hero_selector=True,
            explicit_nn_buckets=False,
            has_opp_adapter_override=False,
        )
        == base_m
    )

    # End-to-end Mortal search with default `nn_buckets=()` and patched `_OpponentAdapter`:
    # - tick 0: n_hero=500+500=1000 <= 1024, n_opp=524+524=1048 in (1024, 1152] -> STAYS MERGED!
    # - tick 1: n_hero=520+520=1040 > 1024 -> safely respects max_hero_bucket=1024!
    # - ticks 2..4: resumes lockstep cleanly with 100% bit-exact parity.
    def _prep_mortal_1152(cohort: int, tick: int) -> dict[str, Any]:
        if tick == 0:
            nh, no = 500, 524
        elif tick == 1:
            nh, no = 520, 480
        else:
            nh, no = 490, 510
        return _make_mortal_prep(cohort, tick, b_s=524, n_alive=1024, n_hero=nh, n_opp=no)

    res_m = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=1024,
        nn_buckets=(),
        prep_fn=_prep_mortal_1152,
        selector_mode="merged",
        max_ticks_by_cohort=(5, 4),
        warmup_on_cpu=True,
        use_patched_adapter=True,
    )
    res_ref = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=1024,
        nn_buckets=(),
        prep_fn=_prep_mortal_1152,
        selector_mode="single_only",
        max_ticks_by_cohort=(5, 4),
        warmup_on_cpu=True,
        use_patched_adapter=True,
    )
    assert res_m["per_cohort"] == res_ref["per_cohort"]
    assert res_m["warmup_buckets_seen"] == [(*base_m, 1152)]
    assert (500, 500) in res_m["merged_hero_calls"]
    assert 1048 in res_m["opp_launch_sizes"]
    assert 1152 in res_m["opp_launch_batches"]
    assert all(h0 + h1 <= 1024 for h0, h1 in res_m["merged_hero_calls"])


def test_hard_root_accum_lockstep_and_single_cohort_parity() -> None:
    """Lockstep + 1-cohort tail accumulation pauses hard lanes, flushes in batches, bit-exact."""
    # Cohort 0 has longer games (10-12 turns) while Cohort 1 finishes in 4-5 turns, exercising:
    # 1) dual-cohort lockstep accumulation + threshold flush across Mortal(P2) & Epsilon
    # 2) lockstep exit flush when Cohort 1 finishes while Cohort 0 has paused lanes
    # 3) 1-cohort tail accumulation loop draining Cohort 0 down to n_alive = 1
    c0_scripts = [
        [
            ("hero", True, 11),
            ("opp", False, 12),
            ("hero", False, 13),
            ("hero", True, 14),
            ("opp", False, 15),
            ("hero", False, 16),
            ("hero", True, 17),
            ("opp", False, 18),
            ("hero", True, 19),
            ("hero", False, 20),
        ],
        [
            ("opp", False, 21),
            ("hero", False, 22),
            ("hero", True, 23),
            ("opp", False, 24),
            ("hero", False, 25),
            ("hero", True, 26),
            ("opp", False, 27),
            ("hero", True, 28),
        ],
        [
            ("hero", False, 31),
            ("hero", True, 32),
            ("opp", False, 33),
            ("hero", False, 34),
            ("opp", False, 35),
            ("hero", True, 36),
            ("hero", False, 37),
            ("hero", True, 38),
            ("opp", False, 39),
        ],
    ]
    c1_scripts = [
        [("hero", True, 41), ("opp", False, 42), ("hero", False, 43), ("hero", True, 44)],
        [("opp", False, 51), ("hero", False, 52), ("hero", True, 53), ("opp", False, 54)],
        [("hero", False, 61), ("opp", False, 62), ("hero", True, 63)],
    ]
    scripts = [c0_scripts, c1_scripts]

    for opp_t, p2_flag in (("mortal0308", True), ("epsilon760", False)):
        res_acc = _run_hard_accum_sim(
            opp_type=opp_t,
            cohort_scripts=scripts,
            cohort_batch=16,
            nn_buckets=(8, 16),
            flush_threshold=4,
            hard_accum_enabled=True,
            enable_p2=p2_flag,
        )
        res_ref = _run_hard_accum_sim(
            opp_type=opp_t,
            cohort_scripts=scripts,
            cohort_batch=16,
            nn_buckets=(8, 16),
            flush_threshold=4,
            hard_accum_enabled=False,
            enable_p2=p2_flag,
        )
        # 100% bit-exact per-game action sequence across both cohorts and opp types.
        assert res_acc["per_game_actions"] == res_ref["per_game_actions"], (
            f"Bit-exact parity failed for opp_type={opp_t}"
        )
        assert res_acc["final_n_paused"] == [0, 0]
        assert res_acc["paused_total"] > 0
        assert res_acc["unpause_calls"]
        assert res_acc["allow_pause_true_calls"] > 0
        assert res_acc["flushed_waves"] < res_ref["baseline_hard_waves"]
        # Confirm both 2-cohort lockstep AND 1-cohort tail accumulation executed!
        assert 2 in res_acc["accum_call_sizes"]
        assert 1 in res_acc["accum_call_sizes"]


def test_hard_root_accum_exit_flush_on_transient_unmerge_spike() -> None:
    """Deadlock guard #2 flushes & steps paused lanes cleanly on transient lockstep unmerge."""
    c0_scripts = [
        [("hero", True, 101), ("hero", False, 102), ("opp", False, 103), ("hero", True, 104)],
        [("hero", False, 111), ("hero", False, 112), ("hero", True, 113), ("opp", False, 114)],
        [("hero", False, 121), ("opp", False, 123), ("hero", False, 124), ("opp", False, 125)],
    ]
    c1_scripts = [
        [("hero", True, 201), ("opp", False, 202), ("hero", False, 203), ("hero", True, 204)],
        [("opp", False, 211), ("hero", False, 212), ("hero", True, 213), ("hero", False, 214)],
        [("hero", False, 221), ("opp", False, 223), ("hero", False, 224), ("opp", False, 225)],
    ]
    # On steps 1 AND 2 (right after tick 0 pauses 1 hard lane in Cohort 0 and 1 in Cohort 1),
    # inject a transient n_hero spike (10 + 10 = 20 > max_bucket=16) so:
    # - step 1 exits lockstep with paused lanes active in BOTH cohorts -> exit flush runs
    # - step 2 ALSO stays unmerged in ping-pong -> proves post-flush unmerged calls see n_paused==0!
    spike = {(0, 1): 9, (1, 1): 9, (0, 2): 9, (1, 2): 9}
    res_acc = _run_hard_accum_sim(
        opp_type="mortal0308",
        cohort_scripts=[c0_scripts, c1_scripts],
        cohort_batch=16,
        nn_buckets=(8, 16),
        flush_threshold=8,
        hard_accum_enabled=True,
        enable_p2=True,
        spike_hero_on_step=spike,
    )
    res_ref = _run_hard_accum_sim(
        opp_type="mortal0308",
        cohort_scripts=[c0_scripts, c1_scripts],
        cohort_batch=16,
        nn_buckets=(8, 16),
        flush_threshold=8,
        hard_accum_enabled=False,
        enable_p2=True,
        spike_hero_on_step=spike,
    )
    assert res_acc["per_game_actions"] == res_ref["per_game_actions"]
    assert res_acc["final_n_paused"] == [0, 0]
    assert res_acc["exit_flush_calls"] >= 1
    assert res_acc["paused_total"] >= 2
    assert len(res_acc["unpause_calls"]) >= 2

    # Verify strict call ordering inside exit flush AND n_paused == 0 on all post-flush unmerged
    # ping-pong calls: for each flushed cohort `u_c`, `hero_call` and `check_p2` must occur
    # strictly BEFORE `unpause`, and `unpause` must occur immediately BEFORE `step`!
    ev_log = res_acc["event_log"]
    flush_idx = next(i for i, (ev, _c, _np) in enumerate(ev_log) if ev == "exit_flush")
    post_flush = ev_log[flush_idx + 1 :]
    unp_indices = [i for i, (ev, _c, _np) in enumerate(post_flush) if ev == "unpause"]
    assert len(unp_indices) >= 2
    seg_start = 0
    for u_i in unp_indices[:2]:
        _, u_c, _ = post_flush[u_i]
        seg_before = [(ev, c) for ev, c, _np in post_flush[seg_start:u_i]]
        assert ("hero_call", u_c) in seg_before, (
            f"Expected hero_call({u_c}) before unpause({u_c}), got {seg_before}"
        )
        assert ("check_p2", u_c) in seg_before, (
            f"Expected check_p2({u_c}) before unpause({u_c}), got {seg_before}"
        )
        nxt_ev, nxt_c, nxt_np = post_flush[u_i + 1]
        assert (nxt_ev, nxt_c, nxt_np) == ("step", u_c, 0), (
            f"Expected ('step', {u_c}, 0) immediately after unpause, got {post_flush[u_i + 1]}"
        )
        seg_start = u_i + 2
    # After both cohorts' exit-flush steps complete, EVERY subsequent unmerged ping-pong
    # `hero_call` MUST observe `n_paused == 0`!
    last_exit_step_idx = unp_indices[1] + 1
    post_flush_unmerged_hero = [
        np_v for ev, _c, np_v in post_flush[last_exit_step_idx + 1 :] if ev == "hero_call"
    ]
    assert post_flush_unmerged_hero, "Expected post-flush unmerged ping-pong hero calls on step 2"
    assert all(p == 0 for p in post_flush_unmerged_hero)


def test_hard_root_accum_all_paused_forces_immediate_flush() -> None:
    """All-paused cohorts (n_hero=0, n_opp=0, n_paused>0) force immediate flush without spin."""
    # Case 1: Dual-cohort lockstep where ALL alive lanes across BOTH cohorts pause on tick 0
    # (2 hard roots < flush_threshold=16 -> tick 1 sees n_hero=0, n_opp=0, n_paused=2).
    scripts_2c = [
        [[("hero", True, 71), ("hero", True, 72)]],
        [[("hero", True, 81), ("hero", True, 82)]],
    ]
    res_2c = _run_hard_accum_sim(
        opp_type="epsilon760",
        cohort_scripts=scripts_2c,
        cohort_batch=8,
        nn_buckets=(8,),
        flush_threshold=16,
        hard_accum_enabled=True,
    )
    ref_2c = _run_hard_accum_sim(
        opp_type="epsilon760",
        cohort_scripts=scripts_2c,
        cohort_batch=8,
        nn_buckets=(8,),
        flush_threshold=16,
        hard_accum_enabled=False,
    )
    assert res_2c["per_game_actions"] == ref_2c["per_game_actions"]
    assert res_2c["final_n_paused"] == [0, 0]
    assert any(res_2c["accum_force_flushes"]), "Expected all-paused guard to force flush in 2c"
    assert max(res_2c["step_counts"]) <= 6, f"Unexpected spin ticks: {res_2c['step_counts']}"

    # Case 2: Single-cohort (`num_cohorts=1`) where the lone lane pauses on tick 0
    # -> tick 1 sees n_hero=0, n_opp=0, n_paused=1 -> forces immediate flush without spinning.
    scripts_1c = [[("hero", True, 91), ("opp", False, 92), ("hero", True, 93)]]
    res_1c = _run_hard_accum_sim(
        opp_type="mortal0308",
        cohort_scripts=[scripts_1c],
        cohort_batch=8,
        nn_buckets=(8,),
        flush_threshold=16,
        hard_accum_enabled=True,
        enable_p2=True,
    )
    ref_1c = _run_hard_accum_sim(
        opp_type="mortal0308",
        cohort_scripts=[scripts_1c],
        cohort_batch=8,
        nn_buckets=(8,),
        flush_threshold=16,
        hard_accum_enabled=False,
        enable_p2=True,
    )
    assert res_1c["per_game_actions"] == ref_1c["per_game_actions"]
    assert res_1c["final_n_paused"] == [0]
    assert any(res_1c["accum_force_flushes"]), "Expected all-paused guard to force flush in 1c"
    assert res_1c["step_counts"][0] <= 7, f"Unexpected spin ticks: {res_1c['step_counts']}"


def test_hard_root_accum_legacy_disabled_and_replay_untouched() -> None:
    """Legacy selector, hard_root_accum_enabled=False, and replay logging stay 100% untouched."""
    scripts = [
        [[("hero", True, 1), ("opp", False, 2), ("hero", False, 3), ("hero", True, 4)]],
        [[("opp", False, 5), ("hero", True, 6), ("hero", False, 7)]],
    ]
    res_legacy = _run_hard_accum_sim(
        opp_type="mortal0308",
        cohort_scripts=scripts,
        flush_threshold=8,
        legacy_selector=True,
    )
    res_disabled = _run_hard_accum_sim(
        opp_type="mortal0308",
        cohort_scripts=scripts,
        flush_threshold=8,
        hard_accum_enabled=False,
    )
    res_replay = _run_hard_accum_sim(
        opp_type="mortal0308",
        cohort_scripts=scripts,
        flush_threshold=8,
        hard_accum_enabled=True,
        with_replay_logger=True,
    )
    res_no_flush = _run_hard_accum_sim(
        opp_type="mortal0308",
        cohort_scripts=scripts,
        flush_threshold=8,
        omit_flush_method=True,
    )
    for tag, res in (
        ("legacy", res_legacy),
        ("disabled", res_disabled),
        ("replay", res_replay),
        ("no_flush", res_no_flush),
    ):
        assert res["per_game_actions"] == res_legacy["per_game_actions"], f"Mismatch on {tag}"
        assert res["accum_call_sizes"] == [], f"Unexpected accum call on {tag}"
        assert res["exit_flush_calls"] == 0, f"Unexpected exit flush on {tag}"
        assert res["unpause_calls"] == [], f"Unexpected unpause call on {tag}"
        assert res["allow_pause_kw_passed"] == 0, f"allow_pause_neg1 leaked on {tag}"
        assert res["final_n_paused"] == [0, 0]
