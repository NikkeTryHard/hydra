from __future__ import annotations

try:
    from _ext_tpu_parity_common import (
        DEFAULT_CUDA_HYDRA3_BIN,
        DEFAULT_CUDA_PARITY_TOOL,
        DEFAULT_EPSILON_CKPT,
        DEFAULT_MORTAL_CKPT,
        DEFAULT_TABLES_DIR,
        DEFAULT_V71_CKPT,
        DEFAULT_V72_CAND_CKPT,
        DEFAULT_V72_OPP_CKPT,
        EPS_FIXED,
        MORTAL_ACT_SPACE,
        MORTAL_IN_CH,
        MORTAL_SEQ_LEN,
        REPO_ROOT,
        Any,
        ExtEvalConfig,
        ParityTolerances,
        Path,
        Sequence,
        _cuda_subprocess_env,
        _import_ext_eval_pool,
        argparse,
        epsilon_forward_single,
        evaluate_ext_tpu,
        jax,
        jnp,
        json,
        load_epsilon_v760_params,
        load_mortal_v4_params,
        mortal_v4_forward_xla,
        np,
        re,
        struct,
        subprocess,
        tempfile,
    )
    from _ext_tpu_parity_e2e_eval_and_invariants import (
        _assert_eval_summary_invariants,
        _resolve_hero_params,
    )
    from _ext_tpu_parity_net_cpu_runners import _make_synthetic_epsilon_row
except ModuleNotFoundError:
    from tests._ext_tpu_parity_common import (
        DEFAULT_CUDA_HYDRA3_BIN,
        DEFAULT_CUDA_PARITY_TOOL,
        DEFAULT_EPSILON_CKPT,
        DEFAULT_MORTAL_CKPT,
        DEFAULT_TABLES_DIR,
        DEFAULT_V71_CKPT,
        DEFAULT_V72_CAND_CKPT,
        DEFAULT_V72_OPP_CKPT,
        EPS_FIXED,
        MORTAL_ACT_SPACE,
        MORTAL_IN_CH,
        MORTAL_SEQ_LEN,
        REPO_ROOT,
        Any,
        ExtEvalConfig,
        ParityTolerances,
        Path,
        Sequence,
        _cuda_subprocess_env,
        _import_ext_eval_pool,
        argparse,
        epsilon_forward_single,
        evaluate_ext_tpu,
        jax,
        jnp,
        json,
        load_epsilon_v760_params,
        load_mortal_v4_params,
        mortal_v4_forward_xla,
        np,
        re,
        struct,
        subprocess,
        tempfile,
    )
    from tests._ext_tpu_parity_e2e_eval_and_invariants import (
        _assert_eval_summary_invariants,
        _resolve_hero_params,
    )
    from tests._ext_tpu_parity_net_cpu_runners import _make_synthetic_epsilon_row


def _run_cuda_direct_net_parity(
    *,
    parity_tool: Path,
    mortal_ckpt: Path,
    epsilon_ckpt: Path,
    seed: int,
) -> None:
    """Verify exact FP32 net parity vs CUDA `hydra3_ext_parity_tool` (`mortal-net`, `epsilon-net`)."""
    assert parity_tool.is_file(), f"Missing CUDA parity tool: {parity_tool}"
    assert mortal_ckpt.is_file(), f"Missing real Mortal weights: {mortal_ckpt}"
    assert epsilon_ckpt.is_file(), f"Missing real Epsilon weights: {epsilon_ckpt}"
    pool_cls = _import_ext_eval_pool()
    cuda_env = _cuda_subprocess_env()
    rng = np.random.default_rng(777)

    with tempfile.TemporaryDirectory(prefix="ext_net_parity_") as tmpdir:
        tmp = Path(tmpdir)

        # 1. Mortal v4 FP32 direct net parity (real ExtEvalPool states + synthetic states).
        m_params = load_mortal_v4_params(mortal_ckpt)
        m_pool = pool_cls(
            tables_dir=str(DEFAULT_TABLES_DIR),
            batch_per_cohort=8,
            num_cohorts=2,
            num_threads=0,
            opp_type="mortal0308",
        )
        m_pool.reset_ext_eval(seed=seed, total_games=16, bidirectional=True, opp_type="mortal0308")
        m_prep = m_pool.prepare_cohort_initial(0, (8,), (8,))
        m_obs_list: list[np.ndarray] = []
        m_mask_list: list[np.ndarray] = []
        n_m_real = int(m_prep.get("n_opp", 0))
        if n_m_real > 0:
            raw_obs = np.asarray(m_prep["opp_obs"], dtype=np.float32)[:n_m_real]
            obs_nchw_real = (
                np.transpose(raw_obs, (0, 2, 1)) if raw_obs.shape[1] == MORTAL_SEQ_LEN else raw_obs
            )
            m_obs_list.append(np.ascontiguousarray(obs_nchw_real, dtype=np.float32))
            m_mask_list.append(
                np.ascontiguousarray(m_prep["opp_mask46"][:n_m_real], dtype=np.uint8)
            )

        n_m_syn = max(4, 12 - n_m_real)
        syn_obs = rng.normal(0.0, 0.25, size=(n_m_syn, MORTAL_IN_CH, MORTAL_SEQ_LEN)).astype(
            np.float32
        )
        syn_mask = np.zeros((n_m_syn, MORTAL_ACT_SPACE), dtype=np.uint8)
        for i in range(n_m_syn):
            syn_mask[i, [i % 34, (i * 5 + 3) % 34, (i * 7 + 11) % 34, 45]] = 1
        m_obs_list.append(syn_obs)
        m_mask_list.append(syn_mask)

        all_obs = np.ascontiguousarray(np.concatenate(m_obs_list, axis=0), dtype=np.float32)
        all_mask = np.ascontiguousarray(np.concatenate(m_mask_list, axis=0), dtype=np.uint8)
        n_m = int(all_obs.shape[0])
        jax_q, jax_act = mortal_v4_forward_xla(
            m_params, jnp.asarray(all_obs), jnp.asarray(all_mask), nlc=False, precision="fp32"
        )
        m_bin = tmp / "mortal_fp32.bin"
        with m_bin.open("wb") as fh:
            fh.write(struct.pack("<i", n_m))
            fh.write(all_obs.astype("<f4").tobytes())
            fh.write(all_mask.astype(np.uint8).tobytes())
            fh.write(np.asarray(jax_q, dtype="<f4").tobytes())
            fh.write(np.asarray(jax_act, dtype="<i4").tobytes())

        m_proc = subprocess.run(
            [str(parity_tool), "mortal-net", str(mortal_ckpt), str(m_bin), "fp32"],
            cwd=str(REPO_ROOT),
            env=cuda_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert m_proc.returncode == 0, f"mortal-net tool failed:\n{m_proc.stdout}\n{m_proc.stderr}"
        m_match = re.search(
            r"MORTAL_NET_PARITY prec=\S+ n=(\d+) agree=(\d+)/(\d+) \([^)]+\) "
            r"max_q_diff=([0-9eE.+\-]+) mean_q_diff=([0-9eE.+\-]+)",
            m_proc.stdout,
        )
        assert m_match is not None, f"Unparsed mortal-net output:\n{m_proc.stdout}"
        m_n, m_agree, m_max_d = (
            int(m_match.group(1)),
            int(m_match.group(2)),
            float(m_match.group(4)),
        )
        assert m_agree == m_n and m_max_d < 5.0e-4, (
            f"Mortal CUDA FP32 parity failed: {m_proc.stdout.strip()}"
        )
        print(f"[PASS] CUDA direct {m_proc.stdout.strip()} (real={n_m_real}, syn={n_m_syn})")

        # 2. Epsilon-Prism v760 FP32 direct net parity (real ExtEvalPool rows + synthetic rows).
        e_params = load_epsilon_v760_params(epsilon_ckpt)
        e_pool = pool_cls(
            tables_dir=str(DEFAULT_TABLES_DIR),
            batch_per_cohort=8,
            num_cohorts=2,
            num_threads=0,
            opp_type="epsilon760",
        )
        e_pool.reset_ext_eval(seed=seed, total_games=16, bidirectional=True, opp_type="epsilon760")
        e_prep = e_pool.prepare_cohort_initial(0, (8,), (8,))
        eps_rows: list[dict[str, Any]] = []
        n_e_real = int(e_prep.get("n_opp", 0))
        if n_e_real > 0:
            eb = e_prep["opp_batch"]
            for i in range(n_e_real):
                ne = int(eb["n_events"][i])
                nt = int(eb["n_trans"][i])
                na = int(eb["n_actions"][i])
                s_i = EPS_FIXED + ne
                eps_rows.append(
                    {
                        "n_events": ne,
                        "n_trans": nt,
                        "n_actions": na,
                        "round_cat": np.asarray(eb["round_cat"][i], dtype=np.int32),
                        "round_scalar": np.asarray(eb["round_scalar"][i], dtype=np.float32).reshape(
                            1
                        ),
                        "seat_cat": np.asarray(eb["seat_cat"][i], dtype=np.int32),
                        "seat_scalar": np.asarray(eb["seat_scalar"][i], dtype=np.float32),
                        "tile_cat": np.asarray(eb["tile_cat"][i], dtype=np.int32),
                        "event_cat": np.asarray(eb["event_cat"][i, :ne], dtype=np.int32),
                        "event_scalar": np.asarray(
                            eb["event_scalar"][i, :ne], dtype=np.float32
                        ).reshape(ne),
                        "rel_codes": np.asarray(eb["rel_codes"][i, :s_i, :s_i], dtype=np.int16),
                        "trans_cat": np.asarray(eb["trans_cat"][i, :nt], dtype=np.int32),
                        "trans_scalar": np.asarray(eb["trans_scalar"][i, :nt], dtype=np.float32),
                        "trans_code": np.asarray(eb["trans_code"][i, :nt], dtype=np.int32),
                        "discard_exact": np.asarray(eb["discard_exact"][i, :nt], dtype=np.float32),
                        "action_col": np.asarray(eb["action_col"][i, :na], dtype=np.int32),
                        "action_exact": np.asarray(eb["action_exact"][i, :na], dtype=np.float32),
                        "prior": np.asarray(eb["prior"][i, :na], dtype=np.float32),
                    }
                )
        eps_rows.extend(
            _make_synthetic_epsilon_row(rng, n_events=ne_syn) for ne_syn in (0, 4, 8, 12)
        )

        e_bin = tmp / "epsilon_fp32.bin"
        with e_bin.open("wb") as fh:
            fh.write(struct.pack("<i", len(eps_rows)))
            for row in eps_rows:
                sc, ch = epsilon_forward_single(e_params, row, precision="fp32")
                ne, nt, na = int(row["n_events"]), int(row["n_trans"]), int(row["n_actions"])
                fh.write(struct.pack("<4i", ne, nt, na, int(ch)))
                for key, dt in (
                    ("round_cat", "<i4"),
                    ("round_scalar", "<f4"),
                    ("seat_cat", "<i4"),
                    ("seat_scalar", "<f4"),
                    ("tile_cat", "<i4"),
                    ("event_cat", "<i4"),
                    ("event_scalar", "<f4"),
                    ("rel_codes", "<i2"),
                    ("trans_cat", "<i4"),
                    ("trans_scalar", "<f4"),
                    ("trans_code", "<i4"),
                    ("discard_exact", "<f4"),
                    ("action_col", "<i4"),
                    ("action_exact", "<f4"),
                    ("prior", "<f4"),
                ):
                    fh.write(np.ascontiguousarray(row[key], dtype=dt).tobytes())
                fh.write(np.ascontiguousarray(sc, dtype="<f4").tobytes())

        e_proc = subprocess.run(
            [str(parity_tool), "epsilon-net", str(epsilon_ckpt), str(e_bin), "fp32"],
            cwd=str(REPO_ROOT),
            env=cuda_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert e_proc.returncode == 0, f"epsilon-net tool failed:\n{e_proc.stdout}\n{e_proc.stderr}"
        e_match = re.search(
            r"EPSILON_NET_PARITY prec=\S+ n=(\d+) agree=(\d+)/(\d+) \([^)]+\) "
            r"max_score_diff=([0-9eE.+\-]+)",
            e_proc.stdout,
        )
        assert e_match is not None, f"Unparsed epsilon-net output:\n{e_proc.stdout}"
        e_n, e_agree, e_max_d = (
            int(e_match.group(1)),
            int(e_match.group(2)),
            float(e_match.group(4)),
        )
        assert e_agree == e_n and e_max_d < 5.0e-4, (
            f"Epsilon CUDA FP32 parity failed: {e_proc.stdout.strip()}"
        )
        print(
            f"[PASS] CUDA direct {e_proc.stdout.strip()} "
            f"(real={n_e_real}, syn={len(eps_rows) - n_e_real})"
        )


def _compare_cuda_vs_tpu_eval(
    opp_type: str,
    cuda_rec: dict[str, Any],
    tpu_rec: dict[str, Any],
    *,
    tol: ParityTolerances,
    strict_exact: bool,
) -> None:
    """Print detailed per-quad & metric diagnostics and assert CUDA vs TPU eval parity."""
    assert int(cuda_rec["games_completed"]) == int(tpu_rec["games_completed"])
    assert int(cuda_rec["quads_completed"]) == int(tpu_rec["quads_completed"])
    assert bool(cuda_rec["aivat_applied"]) == bool(tpu_rec["aivat_applied"])

    c_pl120 = 120.0 * float(cuda_rec["arena_pl_raw"])
    t_pl120 = 120.0 * float(tpu_rec["arena_pl_raw"])
    c_mr, t_mr = float(cuda_rec["mean_rank"]), float(tpu_rec["mean_rank"])
    c_sc, t_sc = float(cuda_rec["mean_score"]), float(tpu_rec["mean_score"])
    c_rr = [float(x) for x in cuda_rec["rank_rates"]]
    t_rr = [float(x) for x in tpu_rec["rank_rates"]]
    c_q = [float(x) for x in cuda_rec.get("quad_pl120_net", [])]
    t_q = [float(x) for x in tpu_rec.get("quad_pl120_net", [])]
    assert len(c_q) == len(t_q), f"[{opp_type}] quad_pl120_net length {len(c_q)} != {len(t_q)}"

    exact_quads = 0
    max_q_diff = 0.0
    print(f"\n[CUDA-PARITY {opp_type}] Per-quad & summary comparison:")
    for qi, (cq, tq) in enumerate(zip(c_q, t_q)):
        qd = abs(tq - cq)
        max_q_diff = max(max_q_diff, qd)
        tag = "EXACT" if qd <= 1.0e-3 else "TIE-FLIP"
        if qd <= 1.0e-3:
            exact_quads += 1
        print(
            f"  quad[{qi}]: cuda_pl120={cq:+7.2f}  tpu_pl120={tq:+7.2f}  delta={tq - cq:+7.2f} ({tag})"
        )

    for dk in ("dir_1v3", "dir_3v1_opp"):
        cd, td = cuda_rec[dk], tpu_rec[dk]
        print(
            f"  {dk:11s}: cuda(PL120={120.0 * float(cd['arena_pl_raw']):+7.2f}, "
            f"MR={float(cd['mean_rank']):.4f}, score={float(cd['mean_score']):.0f}) | "
            f"tpu(PL120={120.0 * float(td['arena_pl_raw']):+7.2f}, "
            f"MR={float(td['mean_rank']):.4f}, score={float(td['mean_score']):.0f})"
        )

    c_cb, t_cb = cuda_rec["combat"], tpu_rec["combat"]
    max_cb_diff = max(
        abs(float(t_cb[k]) - float(c_cb[k]))
        for k in ("win_rate", "dealin_rate", "riichi_rate", "call_rate")
    )
    print(
        f"  net        : PL120 cuda={c_pl120:+.2f} tpu={t_pl120:+.2f} (d={t_pl120 - c_pl120:+.2f}) | "
        f"MR cuda={c_mr:.4f} tpu={t_mr:.4f} | score cuda={c_sc:.0f} tpu={t_sc:.0f}"
    )
    print(
        f"  combat 1v3 : kyoku cuda={c_cb['kyokus']} tpu={t_cb['kyokus']} | "
        f"win={c_cb['win_rate']:.3f}/{t_cb['win_rate']:.3f} "
        f"di={c_cb['dealin_rate']:.3f}/{t_cb['dealin_rate']:.3f} "
        f"rii={c_cb['riichi_rate']:.3f}/{t_cb['riichi_rate']:.3f} "
        f"call={c_cb['call_rate']:.3f}/{t_cb['call_rate']:.3f}"
    )

    if strict_exact:
        assert max_q_diff <= 1.0e-3 and abs(t_pl120 - c_pl120) <= 1.0e-3, (
            f"[{opp_type}] --strict-exact failed: max_q_diff={max_q_diff:.4f}"
        )
    else:
        assert abs(t_pl120 - c_pl120) <= tol.max_pl120_diff, (
            f"[{opp_type}] PL120 diff {t_pl120 - c_pl120:+.2f} exceeds {tol.max_pl120_diff}"
        )
        assert abs(t_mr - c_mr) <= tol.max_mean_rank_diff, (
            f"[{opp_type}] MR diff {t_mr - c_mr:+.4f} exceeds {tol.max_mean_rank_diff}"
        )
        assert abs(t_sc - c_sc) <= tol.max_mean_score_diff, (
            f"[{opp_type}] score diff {t_sc - c_sc:+.1f} exceeds {tol.max_mean_score_diff}"
        )
        rr_diff = max(abs(a - b) for a, b in zip(t_rr, c_rr))
        assert rr_diff <= tol.max_rank_rate_diff, (
            f"[{opp_type}] rank_rates max diff {rr_diff:.4f} exceeds {tol.max_rank_rate_diff}"
        )
        assert max_cb_diff <= tol.max_combat_rate_diff, (
            f"[{opp_type}] combat rate diff {max_cb_diff:.4f} exceeds {tol.max_combat_rate_diff}"
        )

    status = (
        "EXACT_BIT_MATCH"
        if (max_q_diff <= 1.0e-3 and int(c_cb["kyokus"]) == int(t_cb["kyokus"]))
        else "NEAR_EXACT_TIE_FLIP"
    )
    print(f"[PASS] CUDA vs TPU {opp_type:10s} [{status}, exact_quads={exact_quads}/{len(c_q)}]")


def run_cuda_parity_suite(
    *,
    cuda_bin: Path = DEFAULT_CUDA_HYDRA3_BIN,
    parity_tool: Path = DEFAULT_CUDA_PARITY_TOOL,
    gpu: str = "rtx5070",
    games: int = 16,
    batch_per_cohort: int = 4,
    seed: int = 91000,
    cand_ckpt: Path = DEFAULT_V72_CAND_CKPT,
    mortal_ckpt: Path = DEFAULT_MORTAL_CKPT,
    epsilon_ckpt: Path = DEFAULT_EPSILON_CKPT,
    v71_ckpt: Path = DEFAULT_V71_CKPT,
    v72_opp_ckpt: Path = DEFAULT_V72_OPP_CKPT,
    strict_exact: bool = False,
) -> None:
    """Run direct CUDA net parity (`hydra3_ext_parity_tool`) + 4-opponent E2E eval parity."""
    assert cuda_bin.is_file(), f"Missing CUDA hydra3 binary: {cuda_bin}"
    assert cand_ckpt.is_file(), f"Missing real v7.2 candidate checkpoint: {cand_ckpt}"
    assert mortal_ckpt.is_file(), f"Missing real Mortal checkpoint: {mortal_ckpt}"
    assert epsilon_ckpt.is_file(), f"Missing real Epsilon weights: {epsilon_ckpt}"
    assert v71_ckpt.is_file(), f"Missing real Hydra 7.1.1 checkpoint: {v71_ckpt}"
    eff_v72_opp = v72_opp_ckpt if v72_opp_ckpt.is_file() else cand_ckpt

    _run_cuda_direct_net_parity(
        parity_tool=parity_tool,
        mortal_ckpt=mortal_ckpt,
        epsilon_ckpt=epsilon_ckpt,
        seed=seed,
    )

    _, hero_params = _resolve_hero_params(cand_ckpt, "14m")
    cpu_dev = jax.devices("cpu")[0]
    cuda_env = _cuda_subprocess_env()
    tol = ParityTolerances()

    opp_specs: list[tuple[str, Path, str, bool, list[str]]] = [
        ("mortal0308", mortal_ckpt, "fp32", True, ["--opp-fp32"]),
        ("epsilon760", epsilon_ckpt, "tf32", False, ["--opp-prec", "tf32"]),
        ("v71", v71_ckpt, "bf16", False, ["--opp-prec", "bf16"]),
        ("v72", eff_v72_opp, "bf16", False, ["--opp-arch", "14m", "--opp-prec", "bf16"]),
    ]

    with tempfile.TemporaryDirectory(prefix="ext_cuda_parity_") as tmpdir:
        tmp = Path(tmpdir)
        for opp_type, opp_path, opp_prec, opp_fp32, extra_cuda_flags in opp_specs:
            cuda_json = tmp / f"cuda_{opp_type}.json"
            tpu_json = tmp / f"tpu_{opp_type}.json"
            cuda_cmd = [
                str(cuda_bin),
                "eval-v72",
                "--gpu",
                gpu,
                "--cand-type",
                "v72",
                "--cand-arch",
                "14m",
                "--cand",
                str(cand_ckpt),
                "--opp-type",
                opp_type,
                "--opp",
                str(opp_path),
                *extra_cuda_flags,
                "--assets-dir",
                str(DEFAULT_TABLES_DIR),
                "--games",
                str(games),
                "--batch-games",
                str(games),
                "--utility-mode",
                "arena",
                "--uma-lambda",
                "8.5",
                "--seed",
                str(seed),
                "--bidirectional",
                "--aivat",
                "--json-out",
                str(cuda_json),
            ]
            c_proc = subprocess.run(
                cuda_cmd,
                cwd=str(REPO_ROOT),
                env=cuda_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert c_proc.returncode == 0, (
                f"CUDA eval-v72 ({opp_type}) failed (rc={c_proc.returncode}):\n"
                f"{c_proc.stdout}\n{c_proc.stderr}"
            )
            cuda_rec = json.loads(cuda_json.read_text(encoding="utf-8"))

            tpu_cfg = ExtEvalConfig(
                cand_ckpt=str(cand_ckpt),
                opp_type=opp_type,
                opp_ckpt=str(opp_path),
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
                utility_mode="arena",
                uma_lambda=8.5,
                json_out=str(tpu_json),
            )
            tpu_rec = evaluate_ext_tpu(
                tpu_cfg,
                device=cpu_dev,
                hero_params_override=hero_params,
            )
            _assert_eval_summary_invariants(tpu_rec, expected_games=games)
            _compare_cuda_vs_tpu_eval(
                opp_type, cuda_rec, tpu_rec, tol=tol, strict_exact=strict_exact
            )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Native TPU external eval parity & E2E test suite")
    ap.add_argument(
        "--cuda-parity",
        action="store_true",
        help="Also run RTX 5070 CUDA direct net + 4-opponent E2E parity checks",
    )
    ap.add_argument(
        "--cuda-only",
        action="store_true",
        help="Skip default CPU unit/E2E tests and run only --cuda-parity checks",
    )
    ap.add_argument(
        "--strict-exact",
        action="store_true",
        help="Require exact 0-tie-flip match in --cuda-parity mode",
    )
    ap.add_argument(
        "--full-mortal-pallas",
        action="store_true",
        help="Run all 54 blocks in CPU Pallas interpret=True (default: 4 blocks covering all paths)",
    )
    ap.add_argument(
        "--repeat-all",
        action="store_true",
        help="Run repeatability (run1 == run2) across all 4 opponents instead of epsilon760 + v72",
    )
    ap.add_argument("--gpu", default="rtx5070")
    ap.add_argument("--games", type=int, default=16)
    ap.add_argument("--batch-per-cohort", type=int, default=4)
    ap.add_argument("--seed", type=int, default=91000)
    ap.add_argument("--cand-ckpt", type=Path, default=DEFAULT_V72_CAND_CKPT)
    ap.add_argument("--mortal-ckpt", type=Path, default=DEFAULT_MORTAL_CKPT)
    ap.add_argument("--epsilon-ckpt", type=Path, default=DEFAULT_EPSILON_CKPT)
    ap.add_argument("--v71-ckpt", type=Path, default=DEFAULT_V71_CKPT)
    ap.add_argument("--v72-opp-ckpt", type=Path, default=DEFAULT_V72_OPP_CKPT)
    ap.add_argument("--cuda-bin", type=Path, default=DEFAULT_CUDA_HYDRA3_BIN)
    ap.add_argument("--parity-tool", type=Path, default=DEFAULT_CUDA_PARITY_TOOL)
    return ap.parse_args(argv)
