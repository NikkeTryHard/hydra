from __future__ import annotations

try:
    from _blind_fork_eval_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        Any,
        Path,
        _make_grouped_kfold_indices,
        _resolve_cv_group_ids,
        _run_hreal_eval_pairs,
        build_arg_parser,
        evaluate_runtime_ess_tempered_oof,
        fit_dep_phys_frozen_scale,
        fit_deployment_pool_residual,
        fit_infonce_safebayes_calibration,
        grade_paired_disagreements_symmetric,
        math,
        np,
        pytest,
        resolve_bank_root_ids,
        run_calibrate_sb,
        sys,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._blind_fork_eval_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        Any,
        Path,
        _make_grouped_kfold_indices,
        _resolve_cv_group_ids,
        _run_hreal_eval_pairs,
        build_arg_parser,
        evaluate_runtime_ess_tempered_oof,
        fit_dep_phys_frozen_scale,
        fit_deployment_pool_residual,
        fit_infonce_safebayes_calibration,
        grade_paired_disagreements_symmetric,
        math,
        np,
        pytest,
        resolve_bank_root_ids,
        run_calibrate_sb,
        sys,
    )


def test_wave30a_immutable_root_crn_telescoping() -> None:
    """Wave-30A Fix 1: immutable `bank_root_id` copy_idx seeding & exact cross-battle telescoping."""
    import types

    from hydra3_v8.search_v8_tpu import V8SearchConfig

    def _splitmix64(x: int) -> int:
        z = ((x & 0xFFFFFFFFFFFFFFFF) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    class _SeedRecordingSP:
        """Fake `BeliefSearchPool` replicating exact C++ `copy_idx -> (wseed, cseed)` math."""

        num_slots = 1

        def __init__(self) -> None:
            self.load_calls = 0
            self.seen_seeds: dict[tuple[int, int], set[tuple[int, int, int]]] = {}
            self._slot_views: dict[int, dict[str, np.ndarray]] = {}

        def load_stage2_wave_ragged(
            self,
            slot: int,
            state_bytes_list: list[bytes],
            worlds: np.ndarray,
            pair_root_idx: np.ndarray,
            pair_cand_actions: np.ndarray,
            *,
            world_valid: np.ndarray | None = None,
            pair_max_ply: np.ndarray | None = None,
            src_kw: np.ndarray | None = None,
            copy_idx: np.ndarray | None = None,
            wave_seed: int = 1,
            payoff: np.ndarray | None = None,
            active_bucket: int = 0,
            auto_step_forced: bool = False,
        ) -> int:
            del world_valid, pair_max_ply, payoff, active_bucket, auto_step_forced
            self.load_calls += 1
            g_w, k_w = int(worlds.shape[0]), int(worlds.shape[1])
            n_pairs = len(pair_root_idx)
            total = n_pairs * k_w
            assert src_kw is not None and copy_idx is not None
            assert src_kw.shape == (g_w, k_w) and copy_idx.shape == (g_w, k_w)
            leaf_util = np.zeros((total,), dtype=np.float32)
            for p_i in range(n_pairs):
                g_loc = int(pair_root_idx[p_i])
                assert 0 <= g_loc < g_w
                row_tag = int.from_bytes(state_bytes_list[g_loc][:4], "little")
                act_id = int(pair_cand_actions[p_i])
                for k_loc in range(k_w):
                    skw = int(src_kw[g_loc, k_loc])
                    cix = int(copy_idx[g_loc, k_loc])
                    salt = ((skw & 0xFFFFFFFF) << 16) ^ (cix & 0xFFFFFFFF)
                    wseed = _splitmix64(wave_seed ^ _splitmix64(salt ^ 0x574F524C44))
                    cseed = _splitmix64(wave_seed ^ _splitmix64(salt ^ 0xC0271E5EED))
                    self.seen_seeds.setdefault((row_tag, skw), set()).add((cix, wseed, cseed))
                    # Make payoff strictly depend on (cseed, wseed, action) so ANY seed drift breaks telescoping!
                    h = _splitmix64(cseed ^ wseed ^ ((act_id + 1) * 0x9E3779B97F4A7C15))
                    u_val = ((h & 0xFFFFFF) / float(1 << 24)) - 0.5
                    leaf_util[p_i * k_w + k_loc] = np.float32(u_val)
            self._slot_views[slot] = {
                "latched": np.ones((total,), dtype=np.uint8),
                "active": np.zeros((total,), dtype=np.uint8),
                "leaf_util": leaf_util,
            }
            return 0

        def get_slot_views(self, slot: int) -> dict[str, np.ndarray]:
            return self._slot_views[slot]

    n_roots, k_eval, eval_seed = 12, 8, 99123
    sb_all = [r.to_bytes(4, "little") + b"\x00\x00\x00\x00" for r in range(n_roots)]
    bank: dict[str, np.ndarray] = {
        "state_bytes": np.frombuffer(b"".join(sb_all), dtype=np.uint8).reshape(n_roots, 8),
        "w_true": np.zeros((n_roots, 4, 37), dtype=np.uint8),
        "w_true_valid": np.array([1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.uint8),
    }
    # 3 policies whose pairwise disagreement subsets differ substantially:
    #   dis(A, B) = {0, 2, 4, 6, 8}
    #   dis(B, C) = {1, 2, 5, 6, 9, 10}
    #   dis(A, C) = {0, 1, 4, 5, 6, 8, 9, 10}  (root 2 agrees A==C; root 6 has 3 distinct actions!)
    act_a = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120], dtype=np.int32)
    act_b = np.array([11, 20, 31, 41, 51, 60, 71, 80, 91, 100, 110, 120], dtype=np.int32)
    act_c = np.array([11, 22, 30, 42, 51, 62, 72, 80, 91, 102, 112, 120], dtype=np.int32)

    mod_eval = types.SimpleNamespace(
        portfolio_cfgs=("c0",),
        portfolio_infs=(None,),
        jits_by_cfg={"c0": {16: None, 32: None}},
        pub_splits={16: (1, 2), 32: (1, 2)},
        rollout_buckets=(16, 32),
        wave_cap=32,
        sharding=None,
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        is_cpu=True,
        hero_meta={},
        infonce_meta=None,
        root_jit=None,
        sb_actor_jit=None,
        b2_is_nwm=False,
    )
    base_cfg = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=k_eval)
    u4 = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)

    # 1) Uncached pairwise compares across 3 different disagreement subsets: exact telescoping + identical seeds!
    sp_uncached = _SeedRecordingSP()
    d_ab, _ = grade_paired_disagreements_symmetric(
        act_a,
        act_b,
        bank["w_true_valid"],
        lambda di, rca: _run_hreal_eval_pairs(
            base_cfg, None, sp_uncached, mod_eval, u4, bank, sb_all, k_eval, eval_seed, di, rca
        ),
    )
    d_bc, _ = grade_paired_disagreements_symmetric(
        act_b,
        act_c,
        bank["w_true_valid"],
        lambda di, rca: _run_hreal_eval_pairs(
            base_cfg, None, sp_uncached, mod_eval, u4, bank, sb_all, k_eval, eval_seed, di, rca
        ),
    )
    d_ac, _ = grade_paired_disagreements_symmetric(
        act_a,
        act_c,
        bank["w_true_valid"],
        lambda di, rca: _run_hreal_eval_pairs(
            base_cfg, None, sp_uncached, mod_eval, u4, bank, sb_all, k_eval, eval_seed, di, rca
        ),
    )
    np.testing.assert_allclose(d_ab + d_bc, d_ac, atol=1.0e-12)
    assert abs((float(np.mean(d_ab)) + float(np.mean(d_bc))) - float(np.mean(d_ac))) < 1.0e-12
    assert d_ab[3] == 0.0 and d_bc[3] == 0.0 and d_ac[3] == 0.0  # invalid w_true skipped
    # Verify multi-wave packing occurred AND every (bank_row, k) received ONE unique immutable seed!
    assert sp_uncached.load_calls >= 6
    assert sp_uncached.seen_seeds
    for (row_tag, _skw), seed_set in sp_uncached.seen_seeds.items():
        assert len(seed_set) == 1, f"Seed drift detected for root {row_tag}: {seed_set}"
        (cix, _, _) = next(iter(seed_set))
        assert cix == row_tag

    # 2) Cached pairwise compares: exact equality with uncached AND zero extra rollouts on (A vs C)!
    sp_cached = _SeedRecordingSP()
    ret_cache: dict[tuple[int, int], np.ndarray] = {}
    dc_ab, _ = grade_paired_disagreements_symmetric(
        act_a,
        act_b,
        bank["w_true_valid"],
        lambda di, rca: _run_hreal_eval_pairs(
            base_cfg,
            None,
            sp_cached,
            mod_eval,
            u4,
            bank,
            sb_all,
            k_eval,
            eval_seed,
            di,
            rca,
            return_cache=ret_cache,
        ),
    )
    dc_bc, _ = grade_paired_disagreements_symmetric(
        act_b,
        act_c,
        bank["w_true_valid"],
        lambda di, rca: _run_hreal_eval_pairs(
            base_cfg,
            None,
            sp_cached,
            mod_eval,
            u4,
            bank,
            sb_all,
            k_eval,
            eval_seed,
            di,
            rca,
            return_cache=ret_cache,
        ),
    )
    calls_before_ac = sp_cached.load_calls
    dc_ac, _ = grade_paired_disagreements_symmetric(
        act_a,
        act_c,
        bank["w_true_valid"],
        lambda di, rca: _run_hreal_eval_pairs(
            base_cfg,
            None,
            sp_cached,
            mod_eval,
            u4,
            bank,
            sb_all,
            k_eval,
            eval_seed,
            di,
            rca,
            return_cache=ret_cache,
        ),
    )
    assert sp_cached.load_calls == calls_before_ac  # 100% cache hits on A vs C!
    np.testing.assert_allclose(dc_ab, d_ab, atol=1.0e-12)
    np.testing.assert_allclose(dc_bc, d_bc, atol=1.0e-12)
    np.testing.assert_allclose(dc_ac, d_ac, atol=1.0e-12)
    np.testing.assert_allclose(dc_ab + dc_bc, dc_ac, atol=1.0e-12)

    # 3) Explicit non-contiguous `root_id` column is passed directly as `copy_idx` without OOB!
    explicit_ids = np.array(
        [1000, 1007, 2042, 3001, 4099, 5123, 6666, 7000, 8192, 9001, 10005, 12345],
        dtype=np.int32,
    )
    bank_exp = {**bank, "root_id": explicit_ids}
    sp_exp = _SeedRecordingSP()
    de_ab, _ = grade_paired_disagreements_symmetric(
        act_a,
        act_b,
        bank_exp["w_true_valid"],
        lambda di, rca: _run_hreal_eval_pairs(
            base_cfg, None, sp_exp, mod_eval, u4, bank_exp, sb_all, k_eval, eval_seed, di, rca
        ),
    )
    de_bc, _ = grade_paired_disagreements_symmetric(
        act_b,
        act_c,
        bank_exp["w_true_valid"],
        lambda di, rca: _run_hreal_eval_pairs(
            base_cfg, None, sp_exp, mod_eval, u4, bank_exp, sb_all, k_eval, eval_seed, di, rca
        ),
    )
    de_ac, _ = grade_paired_disagreements_symmetric(
        act_a,
        act_c,
        bank_exp["w_true_valid"],
        lambda di, rca: _run_hreal_eval_pairs(
            base_cfg, None, sp_exp, mod_eval, u4, bank_exp, sb_all, k_eval, eval_seed, di, rca
        ),
    )
    np.testing.assert_allclose(de_ab + de_bc, de_ac, atol=1.0e-12)
    for (row_tag, _skw), seed_set in sp_exp.seen_seeds.items():
        assert len(seed_set) == 1
        assert next(iter(seed_set))[0] == int(explicit_ids[row_tag])
    # Verify 64-bit external root_id folds deterministically into int32.
    big_ids = resolve_bank_root_ids(
        {"w_true": bank["w_true"][:2], "root_id": np.array([1 << 40, (1 << 40) + 7], np.int64)}
    )
    assert big_ids.dtype == np.int32 and big_ids[0] != big_ids[1]


def test_wave30a_grouped_kfold_zero_quad_leakage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Wave-30A Fix 2: zero `quad_id` train/val leakage + runtime ESS-tempered OOF in calibrate-sb."""
    # 1) `_make_grouped_kfold_indices` with uneven quad sizes puts ZERO quad_id in both train & val.
    quad_sizes = [12, 9, 8, 7, 6, 6, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1]
    quad_ids = np.concatenate(
        [np.full(sz, 1000 + q_i, dtype=np.int64) for q_i, sz in enumerate(quad_sizes)]
    )
    rng = np.random.default_rng(3002)
    rng.shuffle(quad_ids)
    n_rows = int(quad_ids.size)
    splits = _make_grouped_kfold_indices(n_rows, n_folds=5, group_ids=quad_ids)
    assert len(splits) == 5
    seen_val: list[int] = []
    val_sizes: list[int] = []
    for tr, va in splits:
        assert tr.size > 0 and va.size > 0
        assert tr.size + va.size == n_rows
        assert set(tr.tolist()).isdisjoint(set(va.tolist()))
        assert set(quad_ids[tr].tolist()).isdisjoint(set(quad_ids[va].tolist()))
        seen_val.extend(va.tolist())
        val_sizes.append(int(va.size))
    assert sorted(seen_val) == list(range(n_rows))
    assert max(val_sizes) - min(val_sizes) <= max(quad_sizes)
    # Deterministic across repeated invocations.
    splits_2 = _make_grouped_kfold_indices(n_rows, n_folds=5, group_ids=quad_ids)
    for (tr1, va1), (tr2, va2) in zip(splits, splits_2):
        np.testing.assert_array_equal(tr1, tr2)
        np.testing.assert_array_equal(va1, va2)
    # Edge cases: fewer unique groups than n_folds, single group, and group_ids=None fallback.
    few_g = np.array([10, 10, 20, 20, 20, 30], dtype=np.int64)
    few_sp = _make_grouped_kfold_indices(6, n_folds=5, group_ids=few_g)
    assert len(few_sp) == 3
    for tr, va in few_sp:
        assert set(few_g[tr].tolist()).isdisjoint(set(few_g[va].tolist()))
    one_sp = _make_grouped_kfold_indices(4, n_folds=5, group_ids=np.zeros(4, dtype=np.int64))
    assert len(one_sp) == 1 and one_sp[0][0].size == 4 and one_sp[0][1].size == 4
    none_sp = _make_grouped_kfold_indices(10, n_folds=5, group_ids=None)
    assert [va.tolist() for _, va in none_sp] == [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]]

    # 2) `_resolve_cv_group_ids` fallback hierarchy (`quad_id` -> `match_id` -> `row_index`).
    idx_all = np.arange(4, dtype=np.int64)
    g_q, by_q = _resolve_cv_group_ids(
        {"quad_id": np.array([7, 7, 8, 8]), "match_id": np.array([1, 2, 3, 4])}, idx_all
    )
    assert by_q == "quad_id" and g_q is not None and g_q.tolist() == [7, 7, 8, 8]
    g_m, by_m = _resolve_cv_group_ids({"match_id": np.array([11, 11, 12, 12])}, idx_all)
    assert by_m == "match_id" and g_m is not None and g_m.tolist() == [11, 11, 12, 12]
    g_r, by_r = _resolve_cv_group_ids({"margin": np.zeros(4)}, idx_all)
    assert by_r == "row_index" and g_r is None

    # 3) All 3 fitters + `evaluate_runtime_ess_tempered_oof` run cleanly with `group_ids`.
    k_tot = 65
    s_raw = rng.normal(0.0, 1.0, size=(n_rows, k_tot))
    l_raw = rng.normal(0.0, 1.8, size=(n_rows, k_tot))
    phi6 = rng.uniform(0.0, 1.0, size=(n_rows, k_tot, 6))
    z_true = 1.1 * s_raw + 0.7 * l_raw + 0.35 * phi6[:, :, 0] - 0.30 * phi6[:, :, 1]
    z_true -= np.max(z_true, axis=1, keepdims=True)
    probs = np.exp(z_true)
    probs /= np.sum(probs, axis=1, keepdims=True)
    pos = np.clip(np.sum(rng.random((n_rows, 1)) > np.cumsum(probs, axis=1), axis=1), 0, k_tot - 1)
    r_idx = np.arange(n_rows)
    s_in, l_in, phi_in = s_raw.copy(), l_raw.copy(), phi6.copy()
    s_in[r_idx, 0], s_in[r_idx, pos] = s_raw[r_idx, pos], s_raw[r_idx, 0]
    l_in[r_idx, 0], l_in[r_idx, pos] = l_raw[r_idx, pos], l_raw[r_idx, 0]
    phi_in[r_idx, 0], phi_in[r_idx, pos] = phi6[r_idx, pos], phi6[r_idx, 0]
    vp = np.ones((n_rows, k_tot - 1), dtype=np.uint8)

    cal_g = fit_infonce_safebayes_calibration(s_in, l_in, group_ids=quad_ids)
    assert cal_g["n_roots"] == n_rows
    assert cal_g["oof_cv"]["grouped"] is True
    assert cal_g["oof_cv"]["k_folds"] == 5
    assert cal_g["oof_cv"]["n_groups"] == len(quad_sizes)
    assert math.isfinite(cal_g["oof_cv"]["nll"])

    dep_g = fit_deployment_pool_residual(
        s_in, l_in, phi_in[:, :, :4], vp, k_folds=5, ridge_l2=0.1, group_ids=quad_ids
    )
    assert dep_g["grouped_cv"] is True and dep_g["n_groups"] == len(quad_sizes)
    assert dep_g["k_folds"] == 5

    dep6_g = fit_dep_phys_frozen_scale(
        s_in,
        l_in,
        phi_in,
        vp,
        alpha_star=cal_g["alpha_star"],
        beta_star=cal_g["beta_star"],
        k_folds=5,
        lam_grid=(0.2, 0.5, 1.0, 2.0),
        group_ids=quad_ids,
    )
    assert dep6_g["grouped_cv"] is True and dep6_g["n_groups"] == len(quad_sizes)
    assert dep6_g["k_folds"] == 5

    # Runtime ESS-tempered OOF scoring at (ess_floor=0.05, target_k_worlds=64) vs untempered (ess_floor=0.0).
    # Create sharp SafeBayes spikes on half the rows so ESS tempering actively reduces eta_eff!
    l_sharp = l_in.copy()
    l_sharp[: n_rows // 2, 1:] *= 4.0
    l_sharp[: n_rows // 2, 0] *= 4.0
    rt_oof = evaluate_runtime_ess_tempered_oof(
        s_in,
        l_sharp,
        vp,
        group_ids=quad_ids,
        k_folds=5,
        ess_floor=0.05,
        target_k_worlds=64,
    )
    rt_untemp = evaluate_runtime_ess_tempered_oof(
        s_in,
        l_sharp,
        vp,
        group_ids=quad_ids,
        k_folds=5,
        ess_floor=0.0,
        target_k_worlds=64,
    )
    for req_k in (
        "oof_nll",
        "oof_l_dep",
        "top1",
        "top5",
        "top16",
        "mean_rank",
        "ess",
        "mean_eta_eff",
    ):
        assert req_k in rt_oof and math.isfinite(rt_oof[req_k])
    assert rt_oof["grouped_cv"] is True and rt_oof["k_folds"] == 5
    assert rt_oof["ess_floor"] == 0.05 and rt_oof["target_k_worlds"] == 64
    assert rt_oof["mean_eta_eff"] < rt_untemp["mean_eta_eff"]
    assert rt_oof["ess"] > rt_untemp["ess"]
    assert rt_oof["tempered_root_frac"] > 0.0

    # 4) End-to-end mocked `run_calibrate_sb` emits `"cv_grouped_by": "quad_id"` & `"runtime_ess_tempered_oof"`.
    import types

    import hydra3_v8.blind_fork_eval as bfe

    n_b, k_p = 20, 12
    bank_p = tmp_path / "cal_bank.npz"
    desc = np.full((n_b, 32, 16), -1, dtype=np.int8)
    desc[:, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    desc[:, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 5]
    q_arr = np.repeat(np.arange(10, 15, dtype=np.int64), 4)
    np.savez(
        bank_p,
        state_bytes=np.zeros((n_b, 8), dtype=np.uint8),
        tok_pub=np.zeros((n_b, 39, 128), dtype=np.uint16),
        events_u32=np.zeros((n_b, 72), dtype=np.uint32),
        event_lens=np.zeros((n_b,), dtype=np.int32),
        desc_bk=desc,
        legal_counts=np.full((n_b,), 2, dtype=np.int32),
        snaps_bytes=np.zeros((n_b, 3, 16), dtype=np.uint8),
        snap_mask=np.ones((n_b,), dtype=np.uint8),
        w_true=np.zeros((n_b, 4, 37), dtype=np.uint8),
        w_true_valid=np.ones((n_b,), dtype=np.uint8),
        quad_id=q_arr,
    )

    class _CalMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            w = np.ones((g, K, 4, 37), dtype=np.uint8)
            return {
                "worlds_4x37": w,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_list: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            return np.zeros((len(sb_list), int(worlds.shape[1]), 3, 4), dtype=np.uint32)

    fake_ext_pkg = types.ModuleType("hydra3_tpu.ext")
    fake_ext_mod = types.ModuleType("hydra3_tpu.ext.eval_ext_tpu")
    fake_ext_mod.atomic_write_json = lambda _p, _d: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hydra3_tpu", types.ModuleType("hydra3_tpu"))
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext", fake_ext_pkg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext.eval_ext_tpu", fake_ext_mod)
    monkeypatch.setattr(bfe, "_tpu_ext", lambda: _CalMext())
    mod_cal = types.SimpleNamespace(
        hero_meta={},
        infonce_meta={},
        infonce_jit=object(),
        infonce_params=object(),
        infonce_use_physics=False,
        sharding=None,
        root_jit=None,
        sb_actor_jit=None,
        b2_is_nwm=False,
    )
    monkeypatch.setattr(bfe, "_load_models_and_pool", lambda *_a, **_kw: (mod_cal, object()))
    monkeypatch.setattr(
        bfe,
        "_run_root_actor_batched",
        lambda *_a, **_kw: {
            "action_logits": np.tile(np.array([0.4, 0.2] + [-9.0] * 30, np.float32), (n_b, 1)),
            "b1_probs": np.full((n_b, 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((n_b, 3, 34), 0.1, dtype=np.float32),
            "encoded": np.zeros((n_b, 39, 8), dtype=np.float32),
        },
    )
    monkeypatch.setattr(
        bfe.rt,
        "score_worlds_infonce_batched",
        lambda *_a, **_kw: rng.normal(0.0, 1.0, size=(n_b, k_p)),
    )
    monkeypatch.setattr(
        bfe.rt,
        "score_safebayes_riichi_batched",
        lambda **_kw: (
            rng.normal(0.0, 1.0, size=(n_b, k_p)),
            np.ones(n_b, dtype=np.uint8),
            np.zeros((n_b, k_p), dtype=np.float32),
            n_b,
        ),
    )
    ap = build_arg_parser()
    a_cal = ap.parse_args(
        [
            "calibrate-sb",
            "--bank",
            str(bank_p),
            "--cand-ckpt",
            "c.st",
            "--infonce-ckpt",
            "ic.st",
            "--k-prop",
            str(k_p),
        ]
    )
    cal_out = run_calibrate_sb(a_cal)
    assert cal_out["cv_grouped_by"] == "quad_id"
    assert cal_out["oof_cv"]["grouped"] is True
    assert cal_out["deployment_pool_cv"]["grouped_cv"] is True
    assert cal_out["dep_phys_6d_frozen_scale"]["grouped_cv"] is True
    rt_blk = cal_out["runtime_ess_tempered_oof"]
    assert rt_blk["ess_floor"] == 0.05 and rt_blk["target_k_worlds"] == 64
    for mk in ("oof_nll", "oof_l_dep", "top1", "top5", "top16", "mean_rank", "ess", "mean_eta_eff"):
        assert mk in rt_blk and math.isfinite(rt_blk[mk])
