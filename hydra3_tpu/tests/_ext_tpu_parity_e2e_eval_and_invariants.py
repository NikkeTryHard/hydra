from __future__ import annotations

try:
    from _ext_tpu_parity_common import (
        _NON_DETERMINISTIC_KEYS,
        CLEARML_EVAL_LOG_SCRIPT,
        DEFAULT_EPSILON_CKPT,
        DEFAULT_MORTAL_CKPT,
        DEFAULT_TABLES_DIR,
        DEFAULT_V71_CKPT,
        DEFAULT_V72_CAND_CKPT,
        DEFAULT_V72_OPP_CKPT,
        REPO_ROOT,
        Any,
        ExtEvalConfig,
        Path,
        Sequence,
        V72ModelConfig,
        _import_clearml_eval_log,
        _import_ext_eval_pool,
        _RecordingLogger,
        _SyntheticEpsilonAdapter,
        evaluate_ext_tpu,
        init_model_params,
        jax,
        json,
        load_safetensors_params,
        math,
        subprocess,
        sys,
        tempfile,
        time,
    )
    from _ext_tpu_parity_net_cpu_runners import _make_synthetic_epsilon_params
except ModuleNotFoundError:
    from tests._ext_tpu_parity_common import (
        _NON_DETERMINISTIC_KEYS,
        CLEARML_EVAL_LOG_SCRIPT,
        DEFAULT_EPSILON_CKPT,
        DEFAULT_MORTAL_CKPT,
        DEFAULT_TABLES_DIR,
        DEFAULT_V71_CKPT,
        DEFAULT_V72_CAND_CKPT,
        DEFAULT_V72_OPP_CKPT,
        REPO_ROOT,
        Any,
        ExtEvalConfig,
        Path,
        Sequence,
        V72ModelConfig,
        _import_clearml_eval_log,
        _import_ext_eval_pool,
        _RecordingLogger,
        _SyntheticEpsilonAdapter,
        evaluate_ext_tpu,
        init_model_params,
        jax,
        json,
        load_safetensors_params,
        math,
        subprocess,
        sys,
        tempfile,
        time,
    )
    from tests._ext_tpu_parity_net_cpu_runners import _make_synthetic_epsilon_params


def _assert_eval_summary_invariants(rec: dict[str, Any], *, expected_games: int) -> None:
    """Validate structural, simplex, AIVAT, and combat invariants on an eval summary dict."""
    assert int(rec["games_completed"]) == expected_games, (
        f"games_completed={rec['games_completed']} != {expected_games}"
    )
    assert int(rec["games_timed_out"]) == 0, f"games_timed_out={rec['games_timed_out']} != 0"
    assert int(rec["quads_completed"]) == expected_games // 4

    rr = rec["rank_rates"]
    assert isinstance(rr, list) and len(rr) == 4
    assert abs(sum(float(x) for x in rr) - 1.0) < 1.0e-6, f"Simplex violated: {rr}"
    for sub_k in ("dir_1v3", "dir_3v1_opp"):
        sub = rec[sub_k]
        assert int(sub["games"]) == expected_games // 2
        assert abs(sum(float(x) for x in sub["rank_rates"]) - 1.0) < 1.0e-6

    for k in (
        "aivat_vr_factor",
        "aivat_oof_r2",
        "arena_pl120",
        "aivat_arena_pl120",
        "arena_pl_raw",
        "mean_rank",
        "mean_score",
        "pt_7d",
        "pt_9d_rel",
    ):
        assert math.isfinite(float(rec[k])), f"Non-finite field {k}={rec[k]}"

    for ck in ("combat", "combat_3v1", "combat_all"):
        cb = rec.get(ck)
        assert isinstance(cb, dict), f"Missing {ck}"
        assert int(cb["kyokus"]) > 0, f"{ck}.kyokus == 0"
        for rk in (
            "win_rate",
            "tsumo_rate",
            "dealin_rate",
            "riichi_rate",
            "call_rate",
            "dama_rate",
        ):
            rv = float(cb[rk])
            assert math.isfinite(rv) and 0.0 <= rv <= 1.0, f"Invalid {ck}.{rk}={rv}"
    assert int(rec["combat_all"]["kyokus"]) == int(rec["combat"]["kyokus"]) + int(
        rec["combat_3v1"]["kyokus"]
    )
    q_net = rec.get("quad_pl120_net")
    assert isinstance(q_net, list) and len(q_net) == expected_games // 8
    assert all(math.isfinite(float(x)) for x in q_net)


def _strip_timing_fields(rec: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in rec.items() if k not in _NON_DETERMINISTIC_KEYS}


def _assert_bit_exact_repeat(run1: dict[str, Any], run2: dict[str, Any], label: str) -> None:
    d1 = _strip_timing_fields(run1)
    d2 = _strip_timing_fields(run2)
    assert d1.keys() == d2.keys(), f"[{label}] JSON key mismatch on repeat"
    diffs: list[str] = []
    for k in sorted(d1):
        if d1[k] != d2[k]:
            diffs.append(f"{k}: {d1[k]!r} != {d2[k]!r}")
    assert not diffs, f"[{label}] Repeatability mismatch:\n  " + "\n  ".join(diffs[:8])


def _resolve_hero_params(cand_ckpt: Path, cand_arch: str) -> tuple[str, dict[str, jax.Array]]:
    cfg = V72ModelConfig.from_preset(cand_arch)
    if cand_ckpt.is_file():
        return str(cand_ckpt), load_safetensors_params(cand_ckpt, cfg)
    return "__synthetic__", init_model_params(cfg, seed=42)


def _run_e2e_ext_eval_all_opponents_cpu(
    *,
    games: int = 16,
    batch_per_cohort: int = 4,
    seed: int = 91000,
    cand_ckpt: Path = DEFAULT_V72_CAND_CKPT,
    mortal_ckpt: Path = DEFAULT_MORTAL_CKPT,
    epsilon_ckpt: Path = DEFAULT_EPSILON_CKPT,
    v71_ckpt: Path = DEFAULT_V71_CKPT,
    v72_opp_ckpt: Path = DEFAULT_V72_OPP_CKPT,
    repeat_opps: Sequence[str] = ("epsilon760", "v72"),
) -> dict[str, dict[str, Any]]:
    """Run 2-cohort ping/pong `evaluate_ext_tpu` against all 4 opponents + ClearML + repeat."""
    pool_cls = _import_ext_eval_pool()
    cand_str, hero_params = _resolve_hero_params(cand_ckpt, "14m")
    cpu_dev = jax.devices("cpu")[0]
    v72_opp_str = (
        str(v72_opp_ckpt)
        if v72_opp_ckpt.is_file()
        else (str(cand_ckpt) if cand_ckpt.is_file() else "__synthetic__")
    )

    specs: list[tuple[str, str, str, bool]] = [
        (
            "mortal0308",
            str(mortal_ckpt) if mortal_ckpt.is_file() else "__synthetic__",
            "fp32",
            True,
        ),
        (
            "epsilon760",
            str(epsilon_ckpt) if epsilon_ckpt.is_file() else "__synthetic__",
            "tf32",
            False,
        ),
        ("v71", str(v71_ckpt) if v71_ckpt.is_file() else "__synthetic__", "bf16", False),
        ("v72", v72_opp_str, "bf16", False),
    ]

    results: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="ext_tpu_cpu_") as tmpdir:
        tmp = Path(tmpdir)
        json_paths: list[Path] = []
        for idx, (opp_type, opp_ckpt_s, opp_prec, opp_fp32) in enumerate(specs):
            t0 = time.perf_counter()
            json_out = tmp / f"eval_{opp_type}.json"
            cfg = ExtEvalConfig(
                cand_ckpt=cand_str,
                opp_type=opp_type,
                opp_ckpt=opp_ckpt_s,
                cand_arch="14m",
                opp_arch="14m",
                opp_prec=opp_prec,
                opp_fp32=opp_fp32,
                tables_dir=str(DEFAULT_TABLES_DIR),
                games=games,
                cohort_batch=batch_per_cohort,
                nn_buckets=(batch_per_cohort,),
                p2_buckets=(batch_per_cohort,),
                seed=seed,
                bidirectional=True,
                indep_dir_seeds=True,
                use_aivat=True,
                json_out=str(json_out),
            )
            opp_override = None
            if opp_type == "epsilon760" and opp_ckpt_s == "__synthetic__":
                opp_override = _SyntheticEpsilonAdapter(
                    _make_synthetic_epsilon_params(seed=0), opp_prec, cpu_dev
                )

            # Use explicit ExtEvalPool for opponents 0..2 and default create_ext_eval_pool on v72.
            pool = (
                None
                if idx == 3
                else pool_cls(
                    tables_dir=str(DEFAULT_TABLES_DIR),
                    batch_per_cohort=batch_per_cohort,
                    num_cohorts=2,
                    num_threads=0,
                    opp_type=opp_type,
                )
            )
            if pool is not None:
                assert int(pool.batch_per_cohort) == batch_per_cohort
                assert int(pool.num_cohorts) == 2

            rec = evaluate_ext_tpu(
                cfg,
                pool=pool,
                device=cpu_dev,
                hero_params_override=hero_params,
                opp_adapter_override=opp_override,
            )
            _assert_eval_summary_invariants(rec, expected_games=games)
            assert json_out.is_file()
            disk_rec = json.loads(json_out.read_text(encoding="utf-8"))
            assert disk_rec["games_completed"] == games
            results[opp_type] = rec
            json_paths.append(json_out)

            if opp_type in repeat_opps:
                # Re-use existing pool on epsilon760 (verifies reset hygiene) & fresh pool on v72.
                rec2 = evaluate_ext_tpu(
                    cfg,
                    pool=pool,
                    device=cpu_dev,
                    hero_params_override=hero_params,
                    opp_adapter_override=opp_override,
                )
                _assert_bit_exact_repeat(rec, rec2, opp_type)

            print(
                f"[PASS] E2E CPU {opp_type:10s} "
                f"[g={rec['games_completed']}, PL120={rec['arena_pl120']:+.2f}, "
                f"MR={rec['mean_rank']:.3f}, kyoku_1v3={rec['combat']['kyokus']}, "
                f"repeat={'OK' if opp_type in repeat_opps else 'skip'}, "
                f"{time.perf_counter() - t0:.2f}s]"
            )

        # Verify ClearML logger acceptance (both Python API and CLI --dry-run on all 4 JSONs).
        clearml_mod = _import_clearml_eval_log()
        logger = _RecordingLogger()
        for opp_type, rec in results.items():
            clearml_mod.log_eval_record(logger, rec, opp_type, 0)
        red_flags = {
            series: val for title, series, val, _ in logger.scalars if title == "Alerts/Red_Flags"
        }
        for opp_type in results:
            for pfx in ("conservation", "aivat_bias", "aivat_hotelling_hausman", "search_lat_red"):
                assert red_flags.get(f"{pfx}_{opp_type}", 0.0) == 0.0, (
                    f"ClearML RED alert {pfx}_{opp_type} fired"
                )
        ext_recs = {
            "mortal0308": results["mortal0308"],
            "epsilon760": results["epsilon760"],
            "hydra711": results["v71"],
        }
        ext3, dual = clearml_mod.log_composite_and_dual_ruler(logger, ext_recs, 0)
        expected_se_method = (
            "paired_quad_cov" if games >= 16 else "conservative_shared_wall_rho0.11"
        )
        assert ext3 is not None and ext3["se_method"] == expected_se_method
        assert dual is not None and bool(dual["mortal_fp32_verified"])

        cli_proc = subprocess.run(
            [
                sys.executable,
                str(CLEARML_EVAL_LOG_SCRIPT),
                "--dry-run",
                "--name",
                "test_ext_tpu_parity_cpu",
                *[str(p) for p in json_paths],
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert cli_proc.returncode == 0, (
            f"v72_clearml_eval_log.py --dry-run failed (rc={cli_proc.returncode}):\n"
            f"{cli_proc.stdout}\n{cli_proc.stderr}"
        )
        assert "EXT-PAIRED" in cli_proc.stdout and "DUAL-RULER=" in cli_proc.stdout
        print(
            f"[PASS] ClearML JSON dry-run accepted all 4 evals "
            f"(scalars={len(logger.scalars)}, se_method={ext3['se_method']})"
        )
    return results
