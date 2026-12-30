from __future__ import annotations

try:
    from _eval_queue_tpu_common import (
        DEFAULT_P2_BUCKETS,
        Any,
        EvalJobSpec,
        Path,
        V8SearchConfig,
        _assert_raises,
        _make_mock_models,
        _make_valid_vgrp_file,
        _merge_mortal_p2_many,
        _merge_opp_preps_many,
        _MultiPoolRouter,
        build_queue_arg_parser,
        json,
        load_jobs_json,
        np,
        run_eval_queue,
        tempfile,
    )
    from _eval_queue_tpu_mocks import (
        _DeterministicMockOppAdapter,
        _FaithfulMockExtPool,
    )
    from _eval_queue_tpu_search_mocks import (
        _assert_job_summaries_bit_exact,
        _DeterministicMockSearchMext,
        _DeterministicMockSearchPool,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._eval_queue_tpu_common import (
        DEFAULT_P2_BUCKETS,
        Any,
        EvalJobSpec,
        Path,
        V8SearchConfig,
        _assert_raises,
        _make_mock_models,
        _make_valid_vgrp_file,
        _merge_mortal_p2_many,
        _merge_opp_preps_many,
        _MultiPoolRouter,
        build_queue_arg_parser,
        json,
        load_jobs_json,
        np,
        run_eval_queue,
        tempfile,
    )
    from hydra3_v8.tests._eval_queue_tpu_mocks import (
        _DeterministicMockOppAdapter,
        _FaithfulMockExtPool,
    )
    from hydra3_v8.tests._eval_queue_tpu_search_mocks import (
        _assert_job_summaries_bit_exact,
        _DeterministicMockSearchMext,
        _DeterministicMockSearchPool,
    )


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
