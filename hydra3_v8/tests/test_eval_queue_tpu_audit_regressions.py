from __future__ import annotations

try:
    from _eval_queue_tpu_common import (
        Any,
        EvalJobSpec,
        Path,
        V8SearchConfig,
        V8SearchEngine,
        V8SearchTelemetry,
        _assert_raises,
        _make_mock_models,
        _make_valid_vgrp_file,
        _MockHeroCfg,
        _MultiPoolRouter,
        np,
        patch,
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
        Any,
        EvalJobSpec,
        Path,
        V8SearchConfig,
        V8SearchEngine,
        V8SearchTelemetry,
        _assert_raises,
        _make_mock_models,
        _make_valid_vgrp_file,
        _MockHeroCfg,
        _MultiPoolRouter,
        np,
        patch,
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
