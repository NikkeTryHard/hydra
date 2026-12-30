from __future__ import annotations

try:
    from _eval_ext_tail_merge_common import (
        Any,
        Callable,
        _make_mortal_prep,
        _make_v72_prep,
        ext_mod,
        np,
    )
    from _eval_ext_tail_merge_mock_eval_runner import _run_mock_eval
except ModuleNotFoundError:
    from tests._eval_ext_tail_merge_common import (
        Any,
        Callable,
        _make_mortal_prep,
        _make_v72_prep,
        ext_mod,
        np,
    )
    from tests._eval_ext_tail_merge_mock_eval_runner import _run_mock_eval


def test_resolve_tail_merge_alive_cap_modes() -> None:
    """0-ply stays capped at 256; merged search selector scales up to 2 * min(max_b, cfg, pool)."""
    buckets_1024 = (32, 64, 128, 256, 512, 1024)
    buckets_512 = (32, 64, 128, 256, 512)
    buckets_128 = (32, 64, 128)

    # 0-ply (or selector without select_merged_cohort_actions) keeps 256 cap unchanged.
    assert (
        ext_mod._resolve_tail_merge_alive_cap(
            buckets_1024, 1024, 1024, has_merged_hero_selector=False
        )
        == 256
    )
    assert (
        ext_mod._resolve_tail_merge_alive_cap(buckets_128, 128, 128, has_merged_hero_selector=False)
        == 128
    )
    assert (
        ext_mod._resolve_tail_merge_alive_cap(buckets_512, 192, 256, has_merged_hero_selector=False)
        == 192
    )

    # Search mode with merged dual-cohort selector raises cap to 2 * min(buckets[-1], cfg, pool).
    assert (
        ext_mod._resolve_tail_merge_alive_cap(
            buckets_1024, 1024, 1024, has_merged_hero_selector=True
        )
        == 2048
    )
    assert (
        ext_mod._resolve_tail_merge_alive_cap(
            buckets_1024, 768, 1024, has_merged_hero_selector=True
        )
        == 1536
    )
    assert (
        ext_mod._resolve_tail_merge_alive_cap(
            buckets_512, 1024, 1024, has_merged_hero_selector=True
        )
        == 1024
    )
    assert (
        ext_mod._resolve_tail_merge_alive_cap(
            buckets_1024, 1024, 512, has_merged_hero_selector=True
        )
        == 1024
    )


def test_early_tail_merge_1024_search_vs_256_zero_ply() -> None:
    """At n_alive_0 + n_alive_1 == 800 (in (256, 2048]), search merges while 0-ply does not."""
    buckets = (32, 64, 128, 256, 512, 1024)

    # Use small b_s=8 arrays while reporting realistic n_alive=400 per cohort (sum=800).
    def _prep_800(cohort: int, tick: int) -> dict[str, Any]:
        return _make_mortal_prep(
            cohort,
            tick,
            b_s=8,
            n_alive=400,
            n_hero=3,
            n_opp=4,
        )

    def _prep_high(cohort: int, tick: int) -> dict[str, Any]:
        return _make_mortal_prep(
            cohort,
            tick,
            b_s=8,
            n_alive=1025,
            n_hero=3,
            n_opp=4,
        )

    # 1) Search mode with merged selector: 400 + 400 = 800 <= 2048 -> merges immediately!
    res_search = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=1024,
        nn_buckets=buckets,
        prep_fn=_prep_800,
        selector_mode="merged",
        max_ticks_by_cohort=(5, 4),
    )
    res_unmerged_ref = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=1024,
        nn_buckets=buckets,
        prep_fn=_prep_high,
        selector_mode="merged",
        max_ticks_by_cohort=(5, 4),
    )
    assert res_search["per_cohort"] == res_unmerged_ref["per_cohort"]
    assert len(res_search["merged_hero_calls"]) == 4
    assert res_search["opp_launch_sizes"] == [8, 8, 8, 8, 4]
    assert not res_unmerged_ref["merged_hero_calls"]
    assert len(res_unmerged_ref["opp_launch_sizes"]) == 9

    # 2) 0-ply mode: 400 + 400 = 800 > 256 -> stays unmerged in ping-pong overlap!
    res_0ply = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=1024,
        nn_buckets=buckets,
        prep_fn=_prep_800,
        selector_mode="none",
        max_ticks_by_cohort=(5, 4),
    )
    assert res_0ply["opp_launch_sizes"] == [4] * 9
    assert len(res_0ply["zero_ply_hero_batches"]) == 9

    # 3) Search selector without select_merged_cohort_actions: stays at 256 cap -> unmerged!
    res_single_sel = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=1024,
        nn_buckets=buckets,
        prep_fn=_prep_800,
        selector_mode="single_only",
        max_ticks_by_cohort=(5, 4),
    )
    assert res_single_sel["opp_launch_sizes"] == [4] * 9
    assert len(res_single_sel["single_hero_calls"]) == 9


def test_early_tail_merge_2048_search_enforces_max_bucket_guards() -> None:
    """Search merges at n_alive_0 + n_alive_1 == 2048 while rejecting >1024 hero or opp ticks."""
    buckets = (32, 64, 128, 256, 512, 1024)

    # Direct guard checks at max_bucket=1024 (bidirectional 1v3/3v1 split around 512/512).
    assert ext_mod._can_merge_hero_counts({"n_hero": 512}, {"n_hero": 512}, 1024)
    assert not ext_mod._can_merge_hero_counts({"n_hero": 513}, {"n_hero": 512}, 1024)
    p_opp_ok0 = _make_mortal_prep(0, 0, b_s=513, n_alive=1024, n_hero=512, n_opp=512)
    p_opp_ok1 = _make_mortal_prep(1, 0, b_s=513, n_alive=1024, n_hero=512, n_opp=512)
    p_opp_hi1 = _make_mortal_prep(1, 0, b_s=513, n_alive=1024, n_hero=511, n_opp=513)
    assert ext_mod._can_merge_opp_preps(p_opp_ok0, p_opp_ok1, "mortal0308", 1024)
    assert not ext_mod._can_merge_opp_preps(p_opp_ok0, p_opp_hi1, "mortal0308", 1024)

    # End-to-end at cohort_batch=1024, n_alive=1024+1024=2048:
    # - tick 0: n_hero=500+500=1000 <= 1024, n_opp=500+500=1000 <= 1024 -> merges!
    # - tick 1: n_hero=520+520=1040 > 1024 -> _can_merge_hero_counts rejects cleanly!
    # - tick 2: n_opp=520+520=1040 > 1024 -> _can_merge_opp_preps rejects cleanly!
    # - ticks 3..5: n_hero=480+480=960 <= 1024, n_opp=480+480=960 <= 1024 -> resumes merge!
    def _prep_2048(cohort: int, tick: int) -> dict[str, Any]:
        if tick == 0:
            nh, no = 500, 500
        elif tick == 1:
            nh, no = 520, 480
        elif tick == 2:
            nh, no = 480, 520
        else:
            nh, no = 480, 480
        return _make_mortal_prep(
            cohort,
            tick,
            b_s=520,
            n_alive=1024,
            n_hero=nh,
            n_opp=no,
        )

    res_merged = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=1024,
        nn_buckets=buckets,
        prep_fn=_prep_2048,
        selector_mode="merged",
        max_ticks_by_cohort=(6, 5),
    )
    res_ref = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=1024,
        nn_buckets=buckets,
        prep_fn=_prep_2048,
        selector_mode="single_only",
        max_ticks_by_cohort=(6, 5),
    )
    assert res_merged["per_cohort"] == res_ref["per_cohort"]
    assert len(res_merged["merged_hero_calls"]) >= 3
    assert all(h0 + h1 <= 1024 for h0, h1 in res_merged["merged_hero_calls"])
    assert all(sz <= 1024 for sz in res_merged["opp_launch_sizes"])
    assert len(res_merged["opp_launch_sizes"]) < len(res_ref["opp_launch_sizes"])
    assert len(res_merged["single_hero_calls"]) >= 2

    # 0-ply remains strictly unmerged at n_alive=1024+1024=2048 (cap stays 256).
    res_0ply = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=1024,
        nn_buckets=buckets,
        prep_fn=_prep_2048,
        selector_mode="none",
        max_ticks_by_cohort=(6, 5),
    )
    assert res_0ply["per_cohort"] == res_ref["per_cohort"]
    assert len(res_0ply["opp_launch_sizes"]) == 11
    assert len(res_0ply["zero_ply_hero_batches"]) == 11
    assert all(bsz <= 1024 for bsz in res_0ply["zero_ply_hero_batches"])


def test_transient_n_opp_spike_falls_back_once_and_resumes() -> None:
    """Transient n_opp0 + n_opp1 > buckets[-1] never latches tail_merge_disabled permanently."""
    # Unit checks distinguishing structural compatibility from transient bucket capacity.
    p_ok0 = _make_mortal_prep(0, 0, b_s=32, n_alive=10, n_hero=4, n_opp=20)
    p_ok1 = _make_mortal_prep(1, 0, b_s=32, n_alive=10, n_hero=4, n_opp=20)
    assert ext_mod._opp_preps_structurally_mergeable(p_ok0, p_ok1, "mortal0308")
    assert not ext_mod._can_merge_opp_preps(p_ok0, p_ok1, "mortal0308", 32)
    assert ext_mod._can_merge_opp_preps(p_ok0, p_ok1, "mortal0308", 40)

    buckets = (8, 16, 32)
    for opp_type, spike_n, spike_tick in (
        ("mortal0308", 20, 1),
        ("mortal0308", 30, 1),
        ("mortal0308", 20, 0),
        ("v72", 24, 1),
    ):

        def _make_fn(
            *,
            ot: str = opp_type,
            sn: int = spike_n,
            st: int = spike_tick,
            high_alive: bool = False,
        ) -> Callable[[int, int], dict[str, Any]]:
            def _fn(cohort: int, tick: int) -> dict[str, Any]:
                n_o = sn if tick == st else 4
                n_al = 36 if high_alive else 10
                if ot == "mortal0308":
                    return _make_mortal_prep(
                        cohort, tick, b_s=32, n_alive=n_al, n_hero=4, n_opp=n_o
                    )
                return _make_v72_prep(cohort, tick, b_s=32, n_alive=n_al, n_hero=4, n_opp=n_o)

            return _fn

        for sel_mode in ("merged", "none"):
            res = _run_mock_eval(
                opp_type=opp_type,
                cohort_batch=32,
                nn_buckets=buckets,
                prep_fn=_make_fn(high_alive=False),
                selector_mode=sel_mode,
                max_ticks_by_cohort=(6, 5),
                enable_p2=(opp_type == "mortal0308"),
            )
            ref = _run_mock_eval(
                opp_type=opp_type,
                cohort_batch=32,
                nn_buckets=buckets,
                prep_fn=_make_fn(high_alive=True),
                selector_mode=sel_mode,
                max_ticks_by_cohort=(6, 5),
                enable_p2=(opp_type == "mortal0308"),
            )
            # 100% bit-exact per-cohort parity with unmerged baseline across all ticks.
            assert res["per_cohort"] == ref["per_cohort"], (
                f"Parity mismatch for opp={opp_type}, spike_n={spike_n}, "
                f"spike_tick={spike_tick}, sel_mode={sel_mode}"
            )
            # Merged execution MUST resume after the transient spike (fewer total opp launches).
            assert len(res["opp_launch_sizes"]) < len(ref["opp_launch_sizes"]), (
                "Expected tail merge to resume after transient n_opp spike "
                f"(got {res['opp_launch_sizes']} vs unmerged {ref['opp_launch_sizes']})"
            )
            assert all(sz <= 32 for sz in res["opp_launch_sizes"])
            if sel_mode == "merged":
                # Even after tick-1 spike (whether 1-cohort or 2-cohort fallback), at least
                # 3 merged hero calls must occur across the 6/5-tick run (proving resume!).
                assert len(res["merged_hero_calls"]) >= 3, (
                    "Expected merged search calls to resume after spike, got "
                    f"{res['merged_hero_calls']}"
                )


def test_structural_incompatibility_permanently_disables_tail_merge() -> None:
    """Missing required opponent keys or packed/unpacked mismatch cleanly disables tail merge."""
    p_m_bin = _make_mortal_prep(0, 0, b_s=16, n_alive=6, n_hero=3, n_opp=4)
    p_m_unp = _make_mortal_prep(1, 0, b_s=16, n_alive=6, n_hero=3, n_opp=4, unpacked_mortal=True)
    p_m_nomask = _make_mortal_prep(0, 0, b_s=16, n_alive=6, n_hero=3, n_opp=4, drop_opp_mask=True)
    assert not ext_mod._opp_preps_structurally_mergeable(p_m_bin, p_m_unp, "mortal0308")
    assert not ext_mod._opp_preps_structurally_mergeable(p_m_nomask, p_m_bin, "mortal0308")

    p_v72_ok = _make_v72_prep(0, 0, b_s=16, n_alive=6, n_hero=3, n_opp=4)
    p_v72_bad = _make_v72_prep(
        1, 0, b_s=16, n_alive=6, n_hero=3, n_opp=4, drop_opp_key="opp_legal_counts"
    )
    assert ext_mod._opp_preps_structurally_mergeable(p_v72_ok, p_v72_ok, "v72")
    assert not ext_mod._opp_preps_structurally_mergeable(p_v72_ok, p_v72_bad, "v72")

    p_v71_ok = {
        "n_opp": 2,
        "opp_tokens": np.zeros((16, 39, 64), dtype=np.uint16),
        "opp_cands": np.zeros((16, 40, 16), dtype=np.int8),
        "opp_n_legal": np.ones((16,), dtype=np.int32),
    }
    p_v71_bad = {"n_opp": 2, "opp_tokens": p_v71_ok["opp_tokens"]}
    assert ext_mod._opp_preps_structurally_mergeable(p_v71_ok, p_v71_ok, "v71")
    assert not ext_mod._opp_preps_structurally_mergeable(p_v71_ok, p_v71_bad, "v71")

    # End-to-end: tick 0 omits opp_mask46 (structural failure), ticks 1..4 include it.
    # Because structural failure latches tail_merge_disabled=True, merged selector stays off.
    def _struct_bad_fn(cohort: int, tick: int) -> dict[str, Any]:
        return _make_mortal_prep(
            cohort,
            tick,
            b_s=16,
            n_alive=6,
            n_hero=3,
            n_opp=4,
            drop_opp_mask=(tick == 0),
        )

    def _struct_high_alive_fn(cohort: int, tick: int) -> dict[str, Any]:
        return _make_mortal_prep(
            cohort,
            tick,
            b_s=16,
            n_alive=20,
            n_hero=3,
            n_opp=4,
            drop_opp_mask=(tick == 0),
        )

    res = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=16,
        nn_buckets=(8, 16),
        prep_fn=_struct_bad_fn,
        selector_mode="merged",
        max_ticks_by_cohort=(5, 4),
    )
    ref = _run_mock_eval(
        opp_type="mortal0308",
        cohort_batch=16,
        nn_buckets=(8, 16),
        prep_fn=_struct_high_alive_fn,
        selector_mode="merged",
        max_ticks_by_cohort=(5, 4),
    )
    assert res["per_cohort"] == ref["per_cohort"]
    assert res["merged_hero_calls"] == []
    assert len(res["single_hero_calls"]) == 9
    assert res["opp_launch_sizes"] == [4] * 9


def test_n_hero_sum_guards_lockstep_entry_and_continuation() -> None:
    """n_hero0 + n_hero1 > buckets[-1] guards entry/continuation and resumes once counts fit."""
    assert ext_mod._can_merge_hero_counts({"n_hero": 16}, {"n_hero": 16}, 32)
    assert not ext_mod._can_merge_hero_counts({"n_hero": 17}, {"n_hero": 16}, 32)

    buckets = (8, 16, 32)
    for spike_n, spike_tick in ((20, 1), (30, 1), (20, 0)):

        def _make_fn(
            *,
            sn: int = spike_n,
            st: int = spike_tick,
            high_alive: bool = False,
        ) -> Callable[[int, int], dict[str, Any]]:
            def _fn(cohort: int, tick: int) -> dict[str, Any]:
                n_h = sn if tick == st else 4
                n_al = 36 if high_alive else 10
                return _make_mortal_prep(cohort, tick, b_s=32, n_alive=n_al, n_hero=n_h, n_opp=4)

            return _fn

        for sel_mode in ("merged", "none"):
            res = _run_mock_eval(
                opp_type="mortal0308",
                cohort_batch=32,
                nn_buckets=buckets,
                prep_fn=_make_fn(high_alive=False),
                selector_mode=sel_mode,
                max_ticks_by_cohort=(6, 5),
                enable_p2=True,
            )
            ref = _run_mock_eval(
                opp_type="mortal0308",
                cohort_batch=32,
                nn_buckets=buckets,
                prep_fn=_make_fn(high_alive=True),
                selector_mode=sel_mode,
                max_ticks_by_cohort=(6, 5),
                enable_p2=True,
            )
            assert res["per_cohort"] == ref["per_cohort"], (
                f"Parity mismatch for hero spike_n={spike_n}, spike_tick={spike_tick}, "
                f"sel_mode={sel_mode}"
            )
            assert len(res["opp_launch_sizes"]) < len(ref["opp_launch_sizes"]), (
                "Expected tail merge to resume after n_hero spike "
                f"(got {res['opp_launch_sizes']} vs {ref['opp_launch_sizes']})"
            )
            if sel_mode == "merged":
                assert len(res["merged_hero_calls"]) >= 3
                assert all(h0 + h1 <= 32 for h0, h1 in res["merged_hero_calls"])
            else:
                assert all(bsz <= 32 for bsz in res["zero_ply_hero_batches"])


def test_pingpong_drain_into_transient_spike_resumes_lockstep() -> None:
    """High-alive ping-pong -> drain into transient n_opp spike -> fallback -> lockstep resume."""
    buckets = (8, 16, 32)

    def _make_fn(*, high_alive_always: bool) -> Callable[[int, int], dict[str, Any]]:
        def _fn(cohort: int, tick: int) -> dict[str, Any]:
            # Ticks 0..1: above merge_alive_cap (36 + 36 = 72 > 64) so ping-pong runs with
            # host_future / staged_handle / tpu_pending in flight.
            # Tick 2: n_alive drops <= 32 right on a transient n_opp spike (20 + 20 = 40 > 32).
            # Ticks 3..6: normal tail counts -> must enter merged lockstep cleanly.
            n_al = 36 if (high_alive_always or tick <= 1) else 10
            n_o = 20 if tick == 2 else 4
            return _make_mortal_prep(cohort, tick, b_s=32, n_alive=n_al, n_hero=4, n_opp=n_o)

        return _fn

    for sel_mode in ("merged", "none"):
        res = _run_mock_eval(
            opp_type="mortal0308",
            cohort_batch=32,
            nn_buckets=buckets,
            prep_fn=_make_fn(high_alive_always=False),
            selector_mode=sel_mode,
            max_ticks_by_cohort=(7, 6),
            enable_p2=True,
        )
        ref = _run_mock_eval(
            opp_type="mortal0308",
            cohort_batch=32,
            nn_buckets=buckets,
            prep_fn=_make_fn(high_alive_always=True),
            selector_mode=sel_mode,
            max_ticks_by_cohort=(7, 6),
            enable_p2=True,
        )
        assert res["per_cohort"] == ref["per_cohort"]
        assert len(res["opp_launch_sizes"]) < len(ref["opp_launch_sizes"])
        assert all(sz <= 32 for sz in res["opp_launch_sizes"])
        if sel_mode == "merged":
            assert len(res["merged_hero_calls"]) >= 3
