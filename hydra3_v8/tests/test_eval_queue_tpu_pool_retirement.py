from __future__ import annotations

try:
    from _eval_queue_tpu_common import (
        _REPO_ROOT,
        Any,
        EvalJobSpec,
        Path,
        V8SearchConfig,
        _make_mock_models,
        _make_valid_vgrp_file,
        ensure_tpu_import_path,
        gc,
        json,
        np,
        run_eval_queue,
        tempfile,
        weakref,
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
        _REPO_ROOT,
        Any,
        EvalJobSpec,
        Path,
        V8SearchConfig,
        _make_mock_models,
        _make_valid_vgrp_file,
        ensure_tpu_import_path,
        gc,
        json,
        np,
        run_eval_queue,
        tempfile,
        weakref,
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
