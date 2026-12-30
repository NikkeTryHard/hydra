from __future__ import annotations

try:
    from _balanced_compress_common import (
        Path,
        _make_wave148f_mahjong_fixture,
        compute_compression_ess_stats,
        np,
        pytest,
        sys,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._balanced_compress_common import (
        Path,
        _make_wave148f_mahjong_fixture,
        compute_compression_ess_stats,
        np,
        pytest,
        sys,
    )


def test_wave148f_cpp_fused_rank_cube_stage0_and_stage2_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live C++23 Wave-148F fused Stage-0 & Stage-2 Rank-Cube vs Python parity (`<= 1e-11`)."""
    import importlib

    import hydra3_v8._runtime as rt
    import hydra3_v8.search_v8_tpu as sv8

    monkeypatch.delenv("HYDRA3_DISABLE_CPP_RANK_CUBE", raising=False)
    repo_root = Path(__file__).resolve().parents[2]
    for cand in (
        repo_root / "hydra3_tpu",
        repo_root / "build" / "hydra3-tpu",
        repo_root / "hydra3_tpu" / "cpp" / "build",
    ):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.append(str(cand))
    try:
        mext = importlib.import_module("_mahcu_tpu_ext")
    except ImportError:
        mext = None
    if mext is None or not hasattr(mext, "rank_cube_action_diff_stage0_batch"):
        pytest.skip("_mahcu_tpu_ext.rank_cube_action_diff_stage0_batch not available")
    assert hasattr(mext, "rank_cube_recompress_stage2_batch")

    g_sz, k_prop, k_w = 10, 96, 64
    k0, k1 = 32, 32
    fx = _make_wave148f_mahjong_fixture(g_sz=g_sz, k_prop=k_prop, seed=14811)
    worlds = fx["worlds"]
    wv = fx["wv"]
    lw = fx["lw"]
    phys = fx["phys"]
    tok = fx["tok"]
    sl_faces = fx["sl_faces"]
    hnd = fx["hnd"]
    desc_hard = fx["desc_hard"]
    h_cands = fx["h_cands"]
    root_uids = fx["root_uids"]
    assert isinstance(worlds, np.ndarray)
    assert isinstance(wv, np.ndarray)
    assert isinstance(lw, np.ndarray)
    assert isinstance(phys, np.ndarray)
    assert isinstance(tok, np.ndarray)
    assert isinstance(sl_faces, np.ndarray)
    assert isinstance(hnd, np.ndarray)
    assert isinstance(desc_hard, np.ndarray)
    assert isinstance(h_cands, list)
    assert isinstance(root_uids, np.ndarray)

    pay_custom = np.array([1.25, 0.55, -0.05, -1.75], dtype=np.float64)
    seed_u64 = 0x148F2026CAFEBABE
    temp_val = 0.85

    # 1. Exact parity across stage0_only in {True, False} x use_residual_cv in {True, False}
    #    with root_uids and has_non_discard enabled (0-ULP shared Xoshiro256PP RNG stream).
    for stage0_only in (True, False):
        for use_cv in (False, True):
            s2_cpp: dict[str, object] = {}
            s2_py: dict[str, object] = {}
            cv_cpp: dict[str, object] | None = {} if use_cv else None
            cv_py: dict[str, object] | None = {} if use_cv else None
            tel_cpp = sv8.V8SearchTelemetry()
            tel_py = sv8.V8SearchTelemetry()

            w_c, wv_c, wt_c, ef_c = rt.cube_compress_two_stage_packed_np(
                worlds,
                wv,
                lw,
                phys,
                tok,
                k_w,
                seed_u64,
                temp=temp_val,
                shortlist_tile_faces=sl_faces,
                shortlist_has_non_discard=hnd,
                rank_cap_mode=True,
                use_action_diff_features=True,
                payoff=pay_custom,
                telemetry=tel_cpp,
                stage2_ctx_out=s2_cpp,
                residual_cv_ctx_out=cv_cpp,
                stage0_only=stage0_only,
                root_uids=root_uids,
                mext=mext,
            )
            w_p, wv_p, wt_p, ef_p = rt.cube_compress_two_stage_packed_np(
                worlds,
                wv,
                lw,
                phys,
                tok,
                k_w,
                seed_u64,
                temp=temp_val,
                shortlist_tile_faces=sl_faces,
                shortlist_has_non_discard=hnd,
                rank_cap_mode=True,
                use_action_diff_features=True,
                payoff=pay_custom,
                telemetry=tel_py,
                stage2_ctx_out=s2_py,
                residual_cv_ctx_out=cv_py,
                stage0_only=stage0_only,
                root_uids=root_uids,
                mext=None,
            )

            assert np.array_equal(w_c, w_p)
            assert np.array_equal(wv_c, wv_p)
            assert float(np.max(np.abs(wt_c - wt_p))) <= 1.0e-11
            assert ef_c.dtype == np.float32 and ef_p.dtype == np.float32
            assert float(np.max(np.abs(ef_c - ef_p))) <= 1.0e-6

            pn_c = np.asarray(s2_cpp["p_norm"], dtype=np.float64)
            pn_p = np.asarray(s2_py["p_norm"], dtype=np.float64)
            ca_c = np.asarray(s2_cpp["ctrl_all"], dtype=np.float64)
            ca_p = np.asarray(s2_py["ctrl_all"], dtype=np.float64)
            assert float(np.max(np.abs(pn_c - pn_p))) <= 1.0e-11
            assert float(np.max(np.abs(ca_c - ca_p))) <= 1.0e-11
            assert tel_cpp.cube_ess_roots == tel_py.cube_ess_roots
            assert abs(tel_cpp.cube_ess_slot_sum - tel_py.cube_ess_slot_sum) <= 1.0e-11
            assert abs(tel_cpp.cube_ess_hidden_sum - tel_py.cube_ess_hidden_sum) <= 1.0e-11

            # Verify direct C++ ess_frac (f64), ess_slot0, ess_hid0 <= 1e-11 vs reference.
            seed_cube = (seed_u64 ^ 0x43554245) & ((1 << 64) - 1)
            raw_c = mext.rank_cube_action_diff_stage0_batch(
                worlds,
                wv,
                lw,
                phys,
                tok,
                sl_faces,
                pay_custom,
                k0,
                k1,
                seed_cube,
                has_non_discard=hnd.astype(np.uint8),
                root_uids=root_uids,
                temp=temp_val,
                rank_cap_mode=True,
                stage0_only=stage0_only,
                return_idx=True,
            )
            valid_m = (wv > 0) & np.isfinite(lw)
            n_v = np.sum(valid_m, axis=1)
            ef_ref_f64 = np.where(
                n_v > 0,
                (1.0 / np.maximum(np.sum(pn_p * pn_p, axis=1), 1.0e-300)) / np.maximum(n_v, 1),
                0.0,
            )
            assert float(np.max(np.abs(raw_c["ess_frac"] - ef_ref_f64))) <= 1.0e-11
            es0_ref, eh0_ref = compute_compression_ess_stats(
                raw_c["idx"][:, :k0], 2.0 * wt_p[:, :k0]
            )
            assert float(np.max(np.abs(raw_c["ess_slot0"] - es0_ref))) <= 1.0e-11
            assert float(np.max(np.abs(raw_c["ess_hid0"] - eh0_ref))) <= 1.0e-11

            if use_cv:
                assert cv_cpp is not None and cv_py is not None
                assert (
                    float(
                        np.max(
                            np.abs(
                                np.asarray(cv_cpp["ctrl_bank_mean"])
                                - np.asarray(cv_py["ctrl_bank_mean"])
                            )
                        )
                    )
                    <= 1.0e-11
                )
                assert (
                    float(
                        np.max(
                            np.abs(np.asarray(cv_cpp["ctrl_sel"]) - np.asarray(cv_py["ctrl_sel"]))
                        )
                    )
                    <= 1.0e-11
                )

            # Stage-2 survivor recompression parity (both survivor_cols & surv/h_cands/desc_hard).
            sel_roots = [0, 1, 2, 5, 6, 8]
            surv_cols = np.array([[0, 1], [1, 2], [0, 2], [0, 3], [1, 2], [0, 1]], dtype=np.int32)
            csel_c = (
                np.asarray(cv_cpp["ctrl_sel"], dtype=np.float64).copy()
                if use_cv and cv_cpp
                else None
            )
            csel_p = (
                np.asarray(cv_py["ctrl_sel"], dtype=np.float64).copy() if use_cv and cv_py else None
            )
            aligned_c = (
                rt.align_residual_cv_to_candidates_np(cv_cpp, desc_hard, h_cands)
                if use_cv
                else None
            )
            aligned_p = (
                rt.align_residual_cv_to_candidates_np(cv_py, desc_hard, h_cands) if use_cv else None
            )
            cvl_c = None if aligned_c is None else [a.copy() for a in aligned_c[1]]
            cvl_p = None if aligned_p is None else [a.copy() for a in aligned_p[1]]

            w_c2, wv_c2, wt_c2 = w_c.copy(), wv_c.copy(), wt_c.copy()
            w_p2, wv_p2, wt_p2 = w_p.copy(), wv_p.copy(), wt_p.copy()
            es1_c, eh1_c = rt.recompress_rank_cube_stage2_survivors_np(
                s2_cpp,
                w_c2,
                wv_c2,
                wt_c2,
                global_roots=sel_roots,
                local_roots=sel_roots,
                survivor_cols=surv_cols,
                ctrl_sel=csel_c,
                cv_sel_list=cvl_c,
                h_cands=h_cands if use_cv else None,
                desc_hard=desc_hard if use_cv else None,
            )
            es1_p, eh1_p = rt.recompress_rank_cube_stage2_survivors_np(
                s2_py,
                w_p2,
                wv_p2,
                wt_p2,
                global_roots=sel_roots,
                local_roots=sel_roots,
                survivor_cols=surv_cols,
                ctrl_sel=csel_p,
                cv_sel_list=cvl_p,
                h_cands=h_cands if use_cv else None,
                desc_hard=desc_hard if use_cv else None,
            )
            assert np.array_equal(w_c2, w_p2)
            assert np.array_equal(wv_c2, wv_p2)
            assert float(np.max(np.abs(wt_c2 - wt_p2))) <= 1.0e-11
            assert float(np.max(np.abs(es1_c - es1_p))) <= 1.0e-11
            assert float(np.max(np.abs(eh1_c - eh1_p))) <= 1.0e-11
            # Stage-0 prefix [0:k0] and unselected roots untouched.
            assert np.array_equal(w_c2[:, :k0], w_c[:, :k0])
            assert np.array_equal(wt_c2[:, :k0], wt_c[:, :k0])
            if use_cv:
                assert csel_c is not None and csel_p is not None
                assert float(np.max(np.abs(csel_c - csel_p))) <= 1.0e-11
                assert cvl_c is not None and cvl_p is not None
                for g_i in sel_roots:
                    assert float(np.max(np.abs(cvl_c[g_i] - cvl_p[g_i]))) <= 1.0e-11

            # Also verify Stage-2 via (surv, h_cands, desc_hard) including non-discard Pon survivor!
            surv_mix = [np.array([0, min(1, int(hc.size) - 1)], dtype=np.int32) for hc in h_cands]
            surv_mix[2] = np.array([0, int(h_cands[2].size) - 1], dtype=np.int32)  # DISCARD vs PON
            w_cm, wv_cm, wt_cm = w_c.copy(), wv_c.copy(), wt_c.copy()
            w_pm, wv_pm, wt_pm = w_p.copy(), wv_p.copy(), wt_p.copy()
            esm_c, ehm_c = rt.recompress_rank_cube_stage2_survivors_np(
                s2_cpp,
                w_cm,
                wv_cm,
                wt_cm,
                global_roots=[1, 2, 5],
                local_roots=[1, 2, 5],
                surv=surv_mix,
                h_cands=h_cands,
                desc_hard=desc_hard,
            )
            esm_p, ehm_p = rt.recompress_rank_cube_stage2_survivors_np(
                s2_py,
                w_pm,
                wv_pm,
                wt_pm,
                global_roots=[1, 2, 5],
                local_roots=[1, 2, 5],
                surv=surv_mix,
                h_cands=h_cands,
                desc_hard=desc_hard,
            )
            assert np.array_equal(w_cm, w_pm) and np.array_equal(wv_cm, wv_pm)
            assert float(np.max(np.abs(wt_cm - wt_pm))) <= 1.0e-11
            assert float(np.max(np.abs(esm_c - esm_p))) <= 1.0e-11
            assert float(np.max(np.abs(ehm_c - ehm_p))) <= 1.0e-11

            # Deferred Stage-1 materialization parity on remaining roots when stage0_only=True.
            if stage0_only:
                rem = [3, 4, 7, 9]
                esd_c, ehd_c = rt.complete_deferred_rank_cube_stage1_np(
                    s2_cpp, w_c2, wv_c2, wt_c2, global_roots=rem, local_roots=rem
                )
                esd_p, ehd_p = rt.complete_deferred_rank_cube_stage1_np(
                    s2_py, w_p2, wv_p2, wt_p2, global_roots=rem, local_roots=rem
                )
                assert np.array_equal(w_c2, w_p2) and np.array_equal(wv_c2, wv_p2)
                assert float(np.max(np.abs(wt_c2 - wt_p2))) <= 1.0e-11
                assert float(np.max(np.abs(esd_c - esd_p))) <= 1.0e-11
                assert float(np.max(np.abs(ehd_c - ehd_p))) <= 1.0e-11

    # 2. root_uids=None parity + pure-Python (HYDRA3_DISABLE_CPP_RANK_CUBE=1) reference cross-check.
    s2_nru_c: dict[str, object] = {}
    s2_nru_p: dict[str, object] = {}
    w_nc, wv_nc, wt_nc, ef_nc = rt.cube_compress_two_stage_packed_np(
        worlds,
        wv,
        lw,
        phys,
        tok,
        k_w,
        seed_u64,
        temp=temp_val,
        shortlist_tile_faces=sl_faces,
        shortlist_has_non_discard=hnd,
        rank_cap_mode=True,
        use_action_diff_features=True,
        payoff=pay_custom,
        stage2_ctx_out=s2_nru_c,
        stage0_only=False,
        root_uids=None,
        mext=mext,
    )
    with monkeypatch.context() as mp_pure:
        mp_pure.setenv("HYDRA3_DISABLE_CPP_RANK_CUBE", "1")
        _, _, _, ef_pure = rt.cube_compress_two_stage_packed_np(
            worlds,
            wv,
            lw,
            phys,
            tok,
            k_w,
            seed_u64,
            temp=temp_val,
            shortlist_tile_faces=sl_faces,
            shortlist_has_non_discard=hnd,
            rank_cap_mode=True,
            use_action_diff_features=True,
            payoff=pay_custom,
            stage2_ctx_out=s2_nru_p,
            stage0_only=False,
            root_uids=None,
            mext=None,
        )
    assert float(np.max(np.abs(ef_nc - ef_pure))) <= 1.0e-6
    pn_nru = np.asarray(s2_nru_c["p_norm"], dtype=np.float64)
    ca_nru = np.asarray(s2_nru_c["ctrl_all"], dtype=np.float64)
    assert float(np.max(np.abs(pn_nru - np.asarray(s2_nru_p["p_norm"])))) <= 1.0e-11
    assert float(np.max(np.abs(ca_nru - np.asarray(s2_nru_p["ctrl_all"])))) <= 1.0e-11
    # Pathwise moment conservation on both Stage-0 and Stage-1 (incl. unpadded mixed root 2 -C_0).
    for g_i in range(g_sz - 2):
        idx_s0 = w_nc[g_i, :k0, 0, 0].astype(np.intp)
        idx_s1 = w_nc[g_i, k0:, 0, 0].astype(np.intp)
        w_s0 = 2.0 * wt_nc[g_i, :k0]
        w_s1 = 2.0 * wt_nc[g_i, k0:]
        for col in (1, 2, 3):
            diff_v = ca_nru[g_i, :, col] - ca_nru[g_i, :, 0]
            ex = float(pn_nru[g_i] @ diff_v)
            assert abs(float(w_s0 @ diff_v[idx_s0]) - ex) <= 1.0e-11
            assert abs(float(w_s1 @ diff_v[idx_s1]) - ex) <= 1.0e-11
        if g_i == 2:
            ex0 = float(pn_nru[2] @ (-ca_nru[2, :, 0]))
            assert abs(float(w_s0 @ (-ca_nru[2, idx_s0, 0])) - ex0) <= 1.0e-11
            assert abs(float(w_s1 @ (-ca_nru[2, idx_s1, 0])) - ex0) <= 1.0e-11
    # Stage-2 without root_uids still matches C++ vs Python (via rank_cube_compress_batch) <= 1e-11.
    s2_nru_py = {k: v for k, v in s2_nru_c.items() if k != "mext"}
    w_s2c, wv_s2c, wt_s2c = w_nc.copy(), wv_nc.copy(), wt_nc.copy()
    w_s2p, wv_s2p, wt_s2p = w_nc.copy(), wv_nc.copy(), wt_nc.copy()
    sc_nru = np.array([[0, 1], [2, 3], [0, 2]], dtype=np.int32)
    es_nc, eh_nc = rt.recompress_rank_cube_stage2_survivors_np(
        s2_nru_c,
        w_s2c,
        wv_s2c,
        wt_s2c,
        global_roots=[0, 1, 2],
        local_roots=[0, 1, 2],
        survivor_cols=sc_nru,
    )
    es_np, eh_np = rt.recompress_rank_cube_stage2_survivors_np(
        s2_nru_py,
        w_s2p,
        wv_s2p,
        wt_s2p,
        global_roots=[0, 1, 2],
        local_roots=[0, 1, 2],
        survivor_cols=sc_nru,
    )
    assert np.array_equal(w_s2c, w_s2p) and np.array_equal(wv_s2c, wv_s2p)
    assert float(np.max(np.abs(wt_s2c - wt_s2p))) <= 1.0e-11
    assert float(np.max(np.abs(es_nc - es_np))) <= 1.0e-11
    assert float(np.max(np.abs(eh_nc - eh_np))) <= 1.0e-11
