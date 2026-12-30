from __future__ import annotations

try:
    from _balanced_compress_common import (
        Path,
        _pack_w3_mean_bp,
        build_action_diff_compression_features_np,
        compute_per_action_settlement_control_np,
        math,
        np,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._balanced_compress_common import (
        Path,
        _pack_w3_mean_bp,
        build_action_diff_compression_features_np,
        compute_per_action_settlement_control_np,
        math,
        np,
    )


def test_wave78a_theorem115_residual_cv_unbiased_and_variance_reduction() -> None:
    """Lean Theorem #115: opt-in finite-bank paired settlement residual CV across search & BFE."""
    from types import SimpleNamespace

    from hydra3_v8 import _runtime as rt
    from hydra3_v8 import blind_fork_eval as bfe
    from hydra3_v8 import search_v8_tpu as sv8

    # 1) Config, CLI, summary metadata, and Blind-Fork override validation.
    cfg_def = sv8.V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st")
    assert cfg_def.use_residual_cv is False
    cfg_def.validate()
    cfg_cv = sv8.V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", use_residual_cv=True)
    assert cfg_cv.use_residual_cv is True
    cfg_cv.validate()
    ap = sv8.build_arg_parser()
    assert ap.parse_args(["--cand-ckpt", "a.st", "--opp-ckpt", "b.st"]).use_residual_cv is False
    assert (
        ap.parse_args(
            ["--cand-ckpt", "a.st", "--opp-ckpt", "b.st", "--use-residual-cv"]
        ).use_residual_cv
        is True
    )
    assert (
        ap.parse_args(
            ["--cand-ckpt", "a.st", "--opp-ckpt", "b.st", "--no-use-residual-cv"]
        ).use_residual_cv
        is False
    )
    bfe._validate_cfg_override_keys({"use_residual_cv": True})
    bfe._validate_cfg_override_keys({"use_residual_cv": False, "seb_lam": 0.5})
    summ_cv = rt.build_v8_summary_dict(
        {"arena_pl_raw": 0.0},
        sv8.V8SearchTelemetry().to_dict(),
        cfg_cv,
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=False,
        b2_bias=0.0,
    )
    assert summ_cv["search_use_residual_cv"] is True

    # 2) Per-action settlement control helper parity & exact u4_payoff scale.
    rng = np.random.default_rng(7801)
    k_prop, k_w = 64, 32
    k0 = k_w // 2
    sl_1 = np.array([[4, 10, 22, 33]], dtype=np.int32)
    phys_1 = np.zeros((1, k_prop, 3, 4), dtype=np.uint32)
    tok_1 = np.zeros((1, 39, 128), dtype=np.float32)
    tok_1[0, 34:38, 12] = np.array([28000.0, 33500.0, 22500.0, 16000.0], dtype=np.float32) / 1e5
    tok_1[0, 35, 4] = 1.0
    tok_1[0, 38, 7] = 0.78
    tok_1[0, 38, 12] = 1.0 / 8.0
    tok_1[0, 38, 13] = 1.0 / 4.0
    ron_probs = (0.30, 0.14, 0.22, 0.06)
    for k in range(k_prop):
        for m_i, p_r in enumerate(ron_probs):
            face = int(sl_1[0, m_i])
            for o in range(3):
                if rng.random() < p_r:
                    if face < 32:
                        phys_1[0, k, o, 1] |= np.uint32(1 << face)
                    else:
                        phys_1[0, k, o, 2] |= np.uint32(1 << (2 + (face - 32)))
                    phys_1[0, k, o, 3] = _pack_w3_mean_bp(int(rng.choice([320, 640, 1280, 2000])))

    ctrl_helper = compute_per_action_settlement_control_np(phys_1, tok_1, sl_1)
    _, ctrl_from_diff = build_action_diff_compression_features_np(phys_1, tok_1, sl_1)
    assert np.array_equal(ctrl_helper, ctrl_from_diff)
    assert ctrl_helper.shape == (1, k_prop, 4) and ctrl_helper.dtype == np.float64
    ctrl_pad = compute_per_action_settlement_control_np(
        phys_1, tok_1, np.array([[4, -1, 34, 22]], dtype=np.int32)
    )
    assert np.all(ctrl_pad[:, :, 1] == 0.0) and np.all(ctrl_pad[:, :, 2] == 0.0)

    # Skewed posterior on K_prop=64 with correlated rollout payoff Y = mu0 + C + noise.
    lw_1 = (rng.standard_normal((1, k_prop)) * 1.4).astype(np.float64)
    p_norm_1, _, _ = rt._softmax_valid_p_norm_np(np.ones((1, k_prop), dtype=np.uint8), lw_1, 1.0)
    p_true = p_norm_1[0]
    c_bank = ctrl_helper[0]  # [k_prop, 4]
    y_bank = (
        np.array([0.24, 0.18, 0.21, 0.15], dtype=np.float64)[None, :]
        + c_bank
        + 0.08 * rng.standard_normal((k_prop, 4))
    )
    exact_c_mean = p_true @ c_bank  # [4]
    exact_y_mean = p_true @ y_bank  # [4]

    # 3) 2,000 randomized draws across vdc, box_split_cube, and rank_cube.
    n_mc = 2000
    worlds_1 = np.zeros((1, k_prop, 4, 37), dtype=np.uint8)
    for k in range(k_prop):
        worlds_1[0, k, 0, 0] = k
        worlds_1[0, k, 3, :34] = (k % 3) + 1
    worlds_mc = np.broadcast_to(worlds_1, (n_mc, k_prop, 4, 37)).copy()
    wv_mc = np.ones((n_mc, k_prop), dtype=np.uint8)
    lw_mc = np.broadcast_to(lw_1, (n_mc, k_prop)).copy()
    phys_mc = np.broadcast_to(phys_1, (n_mc, k_prop, 3, 4))
    tok_mc = np.broadcast_to(tok_1, (n_mc, 39, 128))
    sl_mc = np.broadcast_to(sl_1, (n_mc, 4))
    lp_zero = np.zeros((4,), dtype=np.float64)

    for mode in ("vdc", "box_split_cube", "rank_cube"):
        cv_ctx: dict[str, object] = {}
        s2_ctx: dict[str, object] = {}
        if mode == "vdc":
            rmeta: dict[str, np.ndarray] = {}
            w_o, _, _ = rt.infonce_systematic_resample_np(
                worlds_mc, wv_mc, lw_mc, k_w, 1.0, 7802, resample_meta_out=rmeta
            )
            rt._populate_residual_cv_ctx_np(
                cv_ctx,
                rmeta["p_norm"],
                rmeta["has_valid"],
                np.broadcast_to(ctrl_helper, (n_mc, k_prop, 4)),
                rmeta["chosen_idx"],
                sl_mc,
            )
            wt_o = np.full((n_mc, k_w), 1.0 / float(k_w), dtype=np.float64)
            sel_idx = rmeta["chosen_idx"]
        else:
            is_rc = mode == "rank_cube"
            w_o, _, wt_o, _ = rt.cube_compress_two_stage_packed_np(
                worlds_mc,
                wv_mc,
                lw_mc,
                phys_mc,
                tok_mc,
                k_w,
                7803 if is_rc else 7804,
                temp=1.0,
                shortlist_tile_faces=sl_mc,
                rank_cap_mode=is_rc,
                use_action_diff_features=is_rc,
                stage2_ctx_out=s2_ctx if is_rc else None,
                residual_cv_ctx_out=cv_ctx,
            )
            sel_idx = w_o[:, :, 0, 0].astype(np.int32)

        c_mean_mc = np.asarray(cv_ctx["ctrl_bank_mean"], dtype=np.float64)
        c_sel_mc = np.asarray(cv_ctx["ctrl_sel"], dtype=np.float64)
        assert c_mean_mc.shape == (n_mc, 4) and c_sel_mc.shape == (n_mc, k_w, 4)

        # Exact 0.00e+00 error when Y == C (Theorem #115 exact control identity).
        for g_chk in (0, 1, n_mc - 1):
            c_m_g = c_mean_mc[g_chk]
            c_w_g = c_sel_mc[g_chk].T
            dec_exact = sv8.select_v8_search_action(
                lp_zero, c_w_g, wt_o[g_chk], 0.0, ctrl_bank_mean=c_m_g, ctrl_worlds=c_w_g
            )
            assert float(np.max(np.abs(dec_exact.q_bar - c_m_g))) == 0.0
            assert dec_exact.crn_se == 0.0
            # Stage-0 prefix also achieves exact 0.00e+00 error when Y == C.
            dec_s0 = sv8.select_v8_search_action(
                lp_zero,
                c_w_g[:, :k0],
                wt_o[g_chk, :k0],
                0.0,
                ctrl_bank_mean=c_m_g,
                ctrl_worlds=c_w_g[:, :k0],
            )
            assert float(np.max(np.abs(dec_s0.q_bar - c_m_g))) == 0.0

        # Vectorized 2,000-draw evaluation matching select_v8_search_action exactly.
        p_w_mc = wt_o / np.sum(wt_o, axis=1, keepdims=True)
        y_sel_mc = y_bank[sel_idx]  # [n_mc, k_w, 4]
        q_raw_mc = np.einsum("gk,gkm->gm", p_w_mc, y_sel_mc)
        q_cv_mc = c_mean_mc + np.einsum("gk,gkm->gm", p_w_mc, y_sel_mc - c_sel_mc)

        # Cross-check scalar select_v8_search_action matches vectorized q_cv_mc bit-tightly.
        dec_0 = sv8.select_v8_search_action(
            lp_zero,
            y_sel_mc[0].T,
            wt_o[0],
            0.0,
            ctrl_bank_mean=c_mean_mc[0],
            ctrl_worlds=c_sel_mc[0].T,
        )
        assert np.allclose(dec_0.q_bar, q_cv_mc[0], atol=1.0e-14, rtol=0.0)

        # Theorem #115 unbiasedness: |E[Q_hat(a)] - E_p[Y(a)]| < 3 SE for every action a.
        # Under vdc, exact p_norm from infonce_systematic_resample_np matches p_true to 1e-15.
        target_y = (
            np.asarray(cv_ctx["p_norm"], dtype=np.float64)[0] @ y_bank
            if mode == "vdc"
            else exact_y_mean
        )
        mu_cv = np.mean(q_cv_mc, axis=0)
        se_cv = np.std(q_cv_mc, axis=0, ddof=1) / math.sqrt(float(n_mc))
        assert bool(np.all(np.abs(mu_cv - target_y) < 3.0 * se_cv + 1.0e-12)), (
            f"{mode}: bias={mu_cv - target_y}, 3*se={3.0 * se_cv}"
        )

        # Paired action-difference variance reduction & rank_cube exact sanity identity.
        d_raw = q_raw_mc[:, 0] - q_raw_mc[:, 1]
        d_cv = q_cv_mc[:, 0] - q_cv_mc[:, 1]
        if mode in ("vdc", "box_split_cube"):
            var_raw = float(np.var(d_raw, ddof=1))
            var_cv = float(np.var(d_cv, ddof=1))
            assert var_cv < 0.5 * var_raw, f"{mode}: var_cv={var_cv} not << var_raw={var_raw}"
        else:
            # rank_cube preserves C_a - C_b pathwise => Q_hat_cv(a) - Q_hat_cv(b) == Q_raw(a) - Q_raw(b)!
            assert float(np.max(np.abs(d_cv - d_raw))) < 1.0e-11
            # Common-mode C_0 variance is still eliminated on individual Q_hat(a)!
            assert float(np.var(q_cv_mc[:, 0], ddof=1)) < 0.5 * float(
                np.var(q_raw_mc[:, 0], ddof=1)
            )

            # Also verify Stage-2 survivor recompression keeps ctrl_sel aligned and exact pair diff!
            surv_cols = np.broadcast_to(np.array([[1, 2]], dtype=np.int32), (8, 2))
            w_s2 = w_o[:8].copy()
            wv_s2 = np.ones((8, k_w), dtype=np.uint8)
            wt_s2 = wt_o[:8].copy()
            csel_s2 = c_sel_mc[:8].copy()
            rt.recompress_rank_cube_stage2_survivors_np(
                s2_ctx,
                w_s2,
                wv_s2,
                wt_s2,
                global_roots=list(range(8)),
                local_roots=list(range(8)),
                survivor_cols=surv_cols,
                ctrl_sel=csel_s2,
            )
            idx_s2 = w_s2[:, :, 0, 0].astype(np.int32)
            assert np.array_equal(csel_s2[:, k0:, :], ctrl_helper[0][idx_s2[:, k0:]])
            y_s2 = y_bank[idx_s2]
            for g_i in range(8):
                pw2 = wt_s2[g_i, k0:] / float(np.sum(wt_s2[g_i, k0:]))
                raw_pair = float(pw2 @ (y_s2[g_i, k0:, 1] - y_s2[g_i, k0:, 2]))
                cv_pair = float(
                    (c_mean_mc[g_i, 1] - c_mean_mc[g_i, 2])
                    + pw2
                    @ (
                        (y_s2[g_i, k0:, 1] - csel_s2[g_i, k0:, 1])
                        - (y_s2[g_i, k0:, 2] - csel_s2[g_i, k0:, 2])
                    )
                )
                assert abs(cv_pair - raw_pair) < 1.0e-11

    # 4) Non-discard shortlist actions (Pon / Pass) receive exact 0.0 control (zero-bias no-op).
    desc_mix = np.full((1, 8, 16), -1, dtype=np.int32)
    desc_mix[0, 0, rt.DESC_COL_KIND] = rt.KIND_DISCARD
    desc_mix[0, 0, rt.DESC_COL_PRIMARY_FACE] = 4
    desc_mix[0, 1, rt.DESC_COL_KIND] = rt.KIND_PON
    desc_mix[0, 1, rt.DESC_COL_PRIMARY_FACE] = 4
    desc_mix[0, 2, rt.DESC_COL_KIND] = rt.KIND_RIICHI_DISCARD
    desc_mix[0, 2, rt.DESC_COL_PRIMARY_FACE] = 22
    desc_mix[0, 3, rt.DESC_COL_KIND] = 0  # Pass
    desc_mix[0, 3, rt.DESC_COL_PRIMARY_FACE] = -1
    h_cands_mix = [np.array([0, 1, 2, 3], dtype=np.int32)]
    sl_mix = rt.extract_shortlist_tile_faces_np(desc_mix, h_cands_mix, max_m=4)
    assert sl_mix.tolist() == [[4, 22]]
    cv_ctx_mix = {
        "ctrl_bank_mean": np.array([[-0.35, -0.12]], dtype=np.float64),
        "ctrl_sel": np.full((1, 4, 2), -0.25, dtype=np.float64),
        "sl_faces": sl_mix,
    }
    aligned = rt.align_residual_cv_to_candidates_np(cv_ctx_mix, desc_mix, h_cands_mix)
    assert aligned is not None
    c_m_l, c_s_l = aligned
    assert c_m_l[0].tolist() == [-0.35, 0.0, -0.12, 0.0]
    assert np.all(c_s_l[0][1] == 0.0) and np.all(c_s_l[0][3] == 0.0)
    assert np.all(c_s_l[0][0] == -0.25) and np.all(c_s_l[0][2] == -0.25)

    # 5) End-to-end sample_hard_worlds + blind_fork_eval._eval_config_on_bank wiring & zero-change OFF.
    phys_calls = {"n": 0}

    class _MockCvMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: object, sb_list: list[bytes], *_a: object, **kw: object
        ) -> dict[str, object]:
            gn = len(sb_list)
            kk = int(kw["K"])  # type: ignore[arg-type]
            return {
                "worlds_4x37": np.broadcast_to(worlds_1[:, :kk], (gn, kk, 4, 37)).copy(),
                "world_valid": np.ones((gn, kk), dtype=np.uint8),
                "log_lik_delta": np.broadcast_to(lw_1[:, :kk], (gn, kk)).copy(),
            }

        def compute_world_physics_batch(
            self, _sp: object, sb_list: list[bytes], w_in: np.ndarray, *_a: object
        ) -> np.ndarray:
            phys_calls["n"] += 1
            gn = len(sb_list)
            kk = int(w_in.shape[1])
            if kk == k_prop:
                return np.broadcast_to(phys_1, (gn, kk, 3, 4)).copy()
            idx_w = w_in[:, :, 0, 0].astype(np.intp)
            return phys_1[0][idx_w].copy()

    # Verify use_residual_cv=False makes ZERO extra physics calls on sqmc_stage0 vdc and returns
    # bit-exact identical (worlds, wv, weights) when use_residual_cv=True!
    cfg_vdc_off = sv8.V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        k_prop=k_prop,
        sqmc_stage0=True,
        resampler="vdc",
        use_residual_cv=False,
    )
    cfg_vdc_on = sv8.V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        k_prop=k_prop,
        sqmc_stage0=True,
        resampler="vdc",
        use_residual_cv=True,
    )
    phys_calls["n"] = 0
    w_off, wv_off, wt_off = rt.sample_hard_worlds(
        cfg=cfg_vdc_off,
        mext=_MockCvMext(),
        sp="SP",
        telemetry=sv8.V8SearchTelemetry(),
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[b"R0"],
        tok_h=tok_1,
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=7810,
        shortlist_tile_faces=sl_1,
    )
    assert phys_calls["n"] == 0
    cv_shw: dict[str, object] = {}
    w_on, wv_on, wt_on = rt.sample_hard_worlds(
        cfg=cfg_vdc_on,
        mext=_MockCvMext(),
        sp="SP",
        telemetry=sv8.V8SearchTelemetry(),
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[b"R0"],
        tok_h=tok_1,
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=7810,
        shortlist_tile_faces=sl_1,
        residual_cv_ctx=cv_shw,
    )
    assert phys_calls["n"] == 1
    assert np.array_equal(w_off, w_on)
    assert np.array_equal(wv_off, wv_on)
    assert np.array_equal(wt_off, wt_on)
    assert np.allclose(np.asarray(cv_shw["ctrl_bank_mean"])[0], exact_c_mean, atol=1.0e-12)
    assert np.array_equal(
        np.asarray(cv_shw["ctrl_sel"])[0], c_bank[w_on[0, :, 0, 0].astype(np.intp)]
    )

    # End-to-end blind_fork_eval._eval_config_on_bank smoke check (vdc + seb_lam=0.5 & rank_cube).
    desc_b = np.full((1, 32, 16), -1, dtype=np.int32)
    for m_i, f_i in enumerate(sl_1[0].tolist()):
        desc_b[0, m_i, rt.DESC_COL_KIND] = rt.KIND_DISCARD
        desc_b[0, m_i, rt.DESC_COL_PRIMARY_FACE] = f_i
    aids_b = np.zeros((1, 32), dtype=np.int32)
    aids_b[0, :4] = [10, 11, 12, 13]
    logits_b = np.full((1, 32), -9.0, dtype=np.float32)
    logits_b[0, :4] = [1.0, 0.9, 0.85, 0.8]
    bank_b = {
        "tok_pub": tok_1,
        "desc_bk": desc_b,
        "legal_counts": np.array([4], dtype=np.int32),
        "cand_actions": aids_b,
        "opp_riichi": np.array([[True, False, False]], dtype=bool),
        "w_true": worlds_1[:, 0].copy(),
        "w_true_valid": np.array([1], dtype=np.uint8),
        "phys_true": phys_1[:, 0].copy(),
    }
    actor_b = {
        "action_logits": logits_b,
        "b1_probs": np.full((1, 4, 37), 0.25, dtype=np.float32),
        "b2_wait_probs": np.full((1, 3, 34), 0.1, dtype=np.float32),
        "b2_danger_probs": np.full((1, 3, 34), 0.15, dtype=np.float32),
    }

    class _FakeRolloutSP:
        num_slots = 2

        def __init__(self) -> None:
            self._lu = np.zeros((1,), dtype=np.float32)
            self._n = 0

        def load_stage2_wave_ragged(
            self,
            _sid: int,
            _sb: list[bytes],
            w_arr: np.ndarray,
            _prl: np.ndarray,
            pca: np.ndarray,
            **_kw: object,
        ) -> int:
            k_cur = int(w_arr.shape[1])
            out_u = np.empty((int(pca.size), k_cur), dtype=np.float32)
            for p_i, act_id in enumerate(np.asarray(pca, dtype=np.int32).tolist()):
                col_a = int(act_id) - 10
                idx_loc = w_arr[0, :, 0, 0].astype(np.intp)
                out_u[p_i] = y_bank[idx_loc, col_a].astype(np.float32)
            self._lu = out_u.ravel()
            self._n = int(self._lu.size)
            return 0

        def get_slot_views(self, _sid: int) -> dict[str, np.ndarray]:
            return {
                "latched": np.ones((self._n,), dtype=np.uint8),
                "active": np.zeros((self._n,), dtype=np.uint8),
                "leaf_util": self._lu,
            }

    mod_b = SimpleNamespace(
        hero_meta={},
        infonce_meta=None,
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        root_jit=lambda *_a: {},
        hero_fwd_p=None,
        b2_is_nwm=False,
        portfolio_cfgs=("p0",),
        portfolio_infs=(None,),
        jits_by_cfg={"p0": {32: lambda *_a: None}},
        pub_splits={32: (0, 0)},
        rollout_buckets=(32, 64, 128),
        wave_cap=128,
        is_cpu=True,
        sb_actor_jit=lambda *_a: {},
    )
    base_b = sv8.V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="__offline__",
        k_worlds=k_w,
        k_prop=k_prop,
        sqmc_stage0=True,
        seq_halving=True,
        tau=0.0,
        margin_thr=5.0,
    )
    u4_arena = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)
    acts_vdc_cv, diag_vdc_cv = bfe._eval_config_on_bank(
        "vdc_cv_seb",
        {"resampler": "vdc", "use_residual_cv": True, "seb_lam": 0.5},
        base_b,
        bank_b,
        [b"R0"],
        actor_b,
        mod_b,
        _MockCvMext(),
        _FakeRolloutSP(),
        u4_arena,
    )
    assert diag_vdc_cv["use_residual_cv"] is True
    assert int(acts_vdc_cv[0]) in (10, 11, 12, 13)

    # rank_cube with seq_halving=True: use_residual_cv=True vs False pick identical winner!
    acts_rc_off, diag_rc_off = bfe._eval_config_on_bank(
        "rc_off",
        {"resampler": "rank_cube", "use_residual_cv": False},
        base_b,
        bank_b,
        [b"R0"],
        actor_b,
        mod_b,
        _MockCvMext(),
        _FakeRolloutSP(),
        u4_arena,
    )
    acts_rc_on, diag_rc_on = bfe._eval_config_on_bank(
        "rc_on",
        {"resampler": "rank_cube", "use_residual_cv": True},
        base_b,
        bank_b,
        [b"R0"],
        actor_b,
        mod_b,
        _MockCvMext(),
        _FakeRolloutSP(),
        u4_arena,
    )
    assert diag_rc_off["use_residual_cv"] is False
    assert diag_rc_on["use_residual_cv"] is True
    assert np.array_equal(acts_rc_off, acts_rc_on)

    # End-to-end V8SearchEngine (single-cohort & merged-cohort) under rank_cube + seq_halving.
    class _FakeEvalPool:
        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            gn = int(slots.size)
            return [f"E{i}".encode() for i in range(gn)], np.broadcast_to(aids_b, (gn, 32)).copy()

    def _run_eng_pair(use_cv_flag: bool) -> tuple[np.ndarray, list[np.ndarray]]:
        cfg_e = sv8.V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=k_w,
            k_prop=k_prop,
            seq_halving=True,
            resampler="rank_cube",
            use_residual_cv=use_cv_flag,
            tau=0.0,
            margin_thr=5.0,
        )
        eng_e = sv8.V8SearchEngine(
            cfg=cfg_e,
            mext=_MockCvMext(),
            eval_pool=_FakeEvalPool(),
            sp=_FakeRolloutSP(),
            root_actor_fn=lambda tok_in, *_a: {
                "action_logits": np.broadcast_to(logits_b, (int(tok_in.shape[0]), 32)).copy(),
                "b1_probs": np.full((int(tok_in.shape[0]), 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((int(tok_in.shape[0]), 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=(None,),
            portfolio_rollout_jits=({32: lambda *_a: None},),
            pub_splits={32: (0, 0)},
            rollout_buckets=(32, 64, 128),
            wave_cap=128,
            u4_payoff=u4_arena,
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            hero_buckets=(2, 4),
        )
        prep_e = {
            "n_hero": 1,
            "hero_tok_pad128_u16": tok_1,
            "hero_events_u32": np.zeros((1, 4), dtype=np.uint32),
            "hero_event_lens": np.array([0], dtype=np.int32),
            "hero_desc_bk": desc_b,
            "hero_legal_counts": np.array([4], dtype=np.int32),
        }
        try:
            c_single = eng_e.select_cohort_actions(0, prep_e)
            c_merged = eng_e.select_merged_cohort_actions([(0, prep_e), (1, prep_e)])
            return c_single, c_merged
        finally:
            eng_e.close()

    eng_s_off, eng_m_off = _run_eng_pair(False)
    eng_s_on, eng_m_on = _run_eng_pair(True)
    assert np.array_equal(eng_s_off, eng_s_on)
    assert all(np.array_equal(a, b) for a, b in zip(eng_m_off, eng_m_on))
