from __future__ import annotations

from ._common import (
    _REPO_ROOT,
    Any,
    Path,
    V8SearchConfig,
    V8SearchTelemetry,
    _assert_raises,
    build_arg_parser,
    build_v8_summary_dict,
    json,
    math,
    np,
    sample_hard_worlds,
    tempfile,
    types,
)


def test_wave61b_stage7_joint_dfa_lpl_wiring() -> None:
    """Verify S7 L_PL calibration loader, mode resolvers, ADR guard, dispatch, and CLI wiring."""
    from hydra3_v8.balanced_compress import build_mahjong_compression_features_np
    from hydra3_v8.blind_fork_eval import build_arg_parser as build_bfe_parser
    from hydra3_v8.joint_dfa_proposal import (
        LplCalibrationParams,
        load_lpl_calibration,
        load_lpl_calibration_cached,
        resolve_proposal_mode,
        resolve_resampler,
    )

    # 1) load_lpl_calibration: default, flat JSON, 2-group arms JSON, and real mortal2k JSON.
    dflt = load_lpl_calibration(None)
    assert dflt == load_lpl_calibration("")
    assert math.isclose(dflt.alpha_bag, 0.9785, abs_tol=1.0e-12)
    assert math.isclose(dflt.alpha_tenpai, 0.4271, abs_tol=1.0e-12)
    assert dflt.beta_bag_34 is None and dflt.beta_tenpai_34 is None
    assert dflt.source == "default_mortal2k_lpl"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        raw_bb = np.linspace(-0.2, 0.4, 34, dtype=np.float64)
        raw_bt = np.linspace(0.5, -0.1, 34, dtype=np.float64)
        flat_p = tmp / "flat_lpl.json"
        flat_p.write_text(
            json.dumps(
                {
                    "alpha_bag": 0.91,
                    "alpha_tenpai": 0.39,
                    "beta_bag_34": raw_bb.tolist(),
                    "beta_tenpai_34": raw_bt.tolist(),
                }
            ),
            encoding="utf-8",
        )
        p_flat = load_lpl_calibration(flat_p)
        assert math.isclose(p_flat.alpha_bag, 0.91, abs_tol=1.0e-12)
        assert math.isclose(p_flat.alpha_tenpai, 0.39, abs_tol=1.0e-12)
        assert p_flat.beta_bag_34 is not None and p_flat.beta_tenpai_34 is not None
        assert p_flat.beta_bag_34.shape == (34,) and p_flat.beta_bag_34.dtype == np.float64
        assert abs(float(np.mean(p_flat.beta_bag_34))) < 1.0e-12
        assert abs(float(np.mean(p_flat.beta_tenpai_34))) < 1.0e-12
        np.testing.assert_allclose(p_flat.beta_bag_34, raw_bb - np.mean(raw_bb), atol=1.0e-12)
        np.testing.assert_allclose(p_flat.beta_tenpai_34, raw_bt - np.mean(raw_bt), atol=1.0e-12)

        grp_p = tmp / "arms_group.json"
        grp_p.write_text(
            json.dumps(
                {
                    "best_calibrated": "lpl_linear",
                    "arms": {
                        "lpl_linear": {
                            "fitted_params": {
                                "alpha_bag": 0.96,
                                "alpha_tenpai": 0.44,
                                "beta_bag_group": {"simples": -0.02, "orphans": 0.05},
                                "beta_tenpai_group": {"simples": -0.06, "orphans": 0.10},
                            }
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        p_grp = load_lpl_calibration(grp_p)
        assert math.isclose(p_grp.alpha_bag, 0.96, abs_tol=1.0e-12)
        assert math.isclose(p_grp.alpha_tenpai, 0.44, abs_tol=1.0e-12)
        assert p_grp.beta_bag_34 is not None and p_grp.beta_tenpai_34 is not None
        assert abs(float(np.mean(p_grp.beta_tenpai_34))) < 1.0e-12
        # Orphan face 0 (1m) and honor 27 (East) > simple face 1 (2m) by exact 0.16!
        assert math.isclose(
            float(p_grp.beta_tenpai_34[0] - p_grp.beta_tenpai_34[1]), 0.16, abs_tol=1.0e-12
        )
        assert math.isclose(
            float(p_grp.beta_tenpai_34[27] - p_grp.beta_tenpai_34[1]), 0.16, abs_tol=1.0e-12
        )

        # Real probe_joint_dfa_lpl_mortal2k.json schema check when present in workspace.
        real_j = Path(_REPO_ROOT) / "v8/evals/p2_wave54_sol_p2b/probe_joint_dfa_lpl_mortal2k.json"
        if real_j.is_file():
            p_real = load_lpl_calibration(real_j)
            assert math.isclose(p_real.alpha_bag, 0.9785400911415638, abs_tol=1.0e-12)
            assert math.isclose(p_real.alpha_tenpai, 0.4271061582422067, abs_tol=1.0e-12)
            assert p_real.beta_bag_34 is not None and p_real.beta_tenpai_34 is not None
            assert p_real.beta_bag_34.shape == (34,) and p_real.beta_tenpai_34.shape == (34,)
            assert abs(float(np.mean(p_real.beta_bag_34))) < 1.0e-12
            assert abs(float(np.mean(p_real.beta_tenpai_34))) < 1.0e-12
            assert p_real.source.endswith(":lpl_linear")

        # 2) Mode resolvers: 100% backward compatibility + explicit overrides + invalid guards.
        assert resolve_proposal_mode("", False) == "legacy"
        assert resolve_proposal_mode("", True) == "constructive"
        assert resolve_proposal_mode("legacy", True) == "legacy"
        assert resolve_proposal_mode("constructive", False) == "constructive"
        assert resolve_proposal_mode("joint_dfa_lpl", False) == "joint_dfa_lpl"
        _assert_raises(ValueError, "--proposal-mode", resolve_proposal_mode, "bogus", False)

        assert resolve_resampler("", False) == "vdc"
        assert resolve_resampler("", True) == "box_split_cube"
        assert resolve_resampler("vdc", True) == "vdc"
        assert resolve_resampler("box_split_cube", False) == "box_split_cube"
        _assert_raises(ValueError, "--resampler", resolve_resampler, "bogus", False)

        # 3) CLI parsing, ADR-V8-KILL-SAFEBAYES guard, and blind_fork_eval CLI wiring.
        parser = build_arg_parser()
        args_s7 = parser.parse_args(
            [
                "--cand-ckpt",
                "a.st",
                "--opp-ckpt",
                "b.st",
                "--proposal-mode",
                "joint_dfa_lpl",
                "--resampler",
                "box_split_cube",
                "--lpl-calib-json",
                str(flat_p),
                "--joint-dfa-mode",
                "scarcity_seq",
                "--k-worlds",
                "64",
            ]
        )
        cfg_s7 = V8SearchConfig(**vars(args_s7))
        cfg_s7.validate()
        assert cfg_s7.proposal_mode == "joint_dfa_lpl"
        assert cfg_s7.resampler == "box_split_cube"
        assert cfg_s7.lpl_calib_json == str(flat_p)
        assert cfg_s7.joint_dfa_mode == "scarcity_seq"

        _assert_raises(
            ValueError,
            "ADR-V8-KILL-SAFEBAYES",
            V8SearchConfig(
                cand_ckpt="a.st",
                opp_ckpt="b.st",
                proposal_mode="joint_dfa_lpl",
                safebayes_eta=0.25,
            ).validate,
        )
        _assert_raises(
            ValueError,
            "--cube-compress",
            V8SearchConfig(
                cand_ckpt="a.st",
                opp_ckpt="b.st",
                resampler="box_split_cube",
                k_worlds=16,
            ).validate,
        )

        bfe_p = build_bfe_parser()
        a_cmp = bfe_p.parse_args(
            [
                "compare",
                "--bank",
                "b.npz",
                "--cand-ckpt",
                "a.st",
                "--proposal-mode",
                "joint_dfa_lpl",
                "--resampler",
                "box_split_cube",
                "--lpl-calib-json",
                str(flat_p),
                "--joint-dfa-mode",
                "scarcity_imh",
            ]
        )
        assert a_cmp.proposal_mode == "joint_dfa_lpl" and a_cmp.resampler == "box_split_cube"
        a_cal = bfe_p.parse_args(
            [
                "calibrate-sb",
                "--bank",
                "b.npz",
                "--cand-ckpt",
                "a.st",
                "--infonce-ckpt",
                "ic.st",
                "--proposal-mode",
                "joint_dfa_lpl",
                "--safebayes-eta",
                "0.0",
            ]
        )
        assert a_cal.proposal_mode == "joint_dfa_lpl" and a_cal.safebayes_eta == 0.0

        # 4) sample_hard_worlds dispatch with fake mext: arg forwarding, telemetry, and seq weights.
        rng = np.random.default_rng(61026)
        g_cnt, k_prop, k_w = 2, 48, 32
        w_pool = rng.integers(0, 4, size=(g_cnt, k_prop, 4, 37), dtype=np.uint8)
        for k_i in range(k_prop):
            w_pool[:, k_i, 0, 0] = k_i
        wv_pool = np.ones((g_cnt, k_prop), dtype=np.uint8)
        lw_seq = rng.normal(0.0, 0.7, size=(g_cnt, k_prop)).astype(np.float64)
        ic_sc = rng.normal(0.0, 0.9, size=(g_cnt, k_prop)).astype(np.float32)
        phys_pool = np.zeros((g_cnt, k_prop, 3, 4), dtype=np.uint32)
        for g in range(g_cnt):
            for k_i in range(k_prop):
                ten = int(k_i % 2 == 0)
                lr = (1 << (4 + (k_i % 3))) if ten else 0
                phys_pool[g, k_i, 0, 0] = lr
                phys_pool[g, k_i, 0, 1] = lr
                phys_pool[g, k_i, 0, 2] = (ten << 4) | (((k_i % 4) + 1) << 16) | ((k_i % 4) << 24)

        seen_calls: list[dict[str, Any]] = []

        class _FakeJointDfaMext:
            def sample_joint_dfa_worlds_batch(
                self,
                sp_in: Any,
                sb_in: list[bytes],
                b1_in: np.ndarray | None,
                b2_in: np.ndarray | None,
                **kw: Any,
            ) -> dict[str, Any]:
                seen_calls.append({"sp": sp_in, "sb": sb_in, "b1": b1_in, "b2": b2_in, **kw})
                kk = int(kw["K"])
                is_seq = kw["mode"] == "scarcity_seq"
                return {
                    "worlds_4x37": w_pool[:, :kk].copy(),
                    "world_valid": wv_pool[:, :kk].copy(),
                    "log_weight_f64": (
                        lw_seq[:, :kk].copy() if is_seq else np.zeros((g_cnt, kk), dtype=np.float64)
                    ),
                    "accept_rate_f64": np.array([0.85, 0.95], dtype=np.float64),
                    "fallback_count": 1,
                    "active_modes_total": 3,
                    "raw_riichi_invalid": 2,
                }

            def compute_world_physics_batch(
                self, _sp: Any, _sb: list[bytes], worlds: np.ndarray, *_a: Any
            ) -> np.ndarray:
                return phys_pool[:, : int(worlds.shape[1])].copy()

        tok_h = np.zeros((g_cnt, 39, 128), dtype=np.uint16)
        b1_h = np.full((g_cnt, 4, 37), 0.25, dtype=np.float32)
        b2_h = np.full((g_cnt, 3, 34), 0.1, dtype=np.float32)
        sl_faces = np.array([[4, 5, 6, -1], [4, 5, -1, -1]], dtype=np.int32)
        sb_list = [b"ROOT0", b"ROOT1"]
        load_lpl_calibration_cached.cache_clear()

        # 4a) Direct runtime guard inside sample_hard_worlds rejects safebayes_eta > 0.
        _assert_raises(
            ValueError,
            "ADR-V8-KILL-SAFEBAYES",
            sample_hard_worlds,
            cfg=V8SearchConfig(
                cand_ckpt="a.st",
                opp_ckpt="b.st",
                k_worlds=k_w,
                proposal_mode="joint_dfa_lpl",
                safebayes_eta=0.1,
            ),
            mext=_FakeJointDfaMext(),
            sp="SP",
            telemetry=V8SearchTelemetry(),
            b2_logit_bias=-1.0,
            infonce_score_fn=None,
            infonce_params=None,
            infonce_use_physics=False,
            sharding=None,
            sb_list=sb_list,
            tok_h=tok_h,
            b1_h=b1_h,
            b2_h=b2_h,
            enc_h=None,
            seed_u64=77,
        )

        # 4b) scarcity_imh direct call: verify exact forwarded args, uniform weights, and telemetry.
        tel_imh = V8SearchTelemetry()
        cfg_imh = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=k_w,
            proposal_mode="joint_dfa_lpl",
            lpl_calib_json=str(flat_p),
            joint_dfa_mode="scarcity_imh",
        )
        w_imh, wv_imh, wt_imh = sample_hard_worlds(
            cfg=cfg_imh,
            mext=_FakeJointDfaMext(),
            sp="SP0",
            telemetry=tel_imh,
            b2_logit_bias=-1.25,
            infonce_score_fn=None,
            infonce_params=None,
            infonce_use_physics=False,
            sharding=None,
            sb_list=sb_list,
            tok_h=tok_h,
            b1_h=b1_h,
            b2_h=b2_h,
            enc_h=None,
            seed_u64=101,
            b2_is_nwm=False,
        )
        assert w_imh.shape == (g_cnt, k_w, 4, 37) and wv_imh.shape == (g_cnt, k_w)
        np.testing.assert_allclose(wt_imh, np.ones((g_cnt, k_w), dtype=np.float64), atol=1.0e-12)
        c0 = seen_calls[-1]
        assert c0["sp"] == "SP0" and c0["K"] == k_w and c0["seed"] == 101
        assert math.isclose(c0["b2_logit_bias"], -1.25, abs_tol=1.0e-12)
        assert c0["b2_is_nwm"] is False and c0["mode"] == "scarcity_imh"
        assert c0["burn_in"] == 8 and c0["n_chains"] == 16 and c0["delta"] == 0.25
        assert c0["non_riichi_genbutsu"] is True
        assert math.isclose(c0["alpha_bag"], 0.91, abs_tol=1.0e-12)
        assert math.isclose(c0["alpha_tenpai"], 0.39, abs_tol=1.0e-12)
        np.testing.assert_allclose(c0["beta_bag_34"], p_flat.beta_bag_34, atol=1.0e-12)
        np.testing.assert_allclose(c0["beta_tenpai_34"], p_flat.beta_tenpai_34, atol=1.0e-12)
        td_imh = tel_imh.to_dict()
        assert td_imh["joint_dfa_roots"] == g_cnt
        assert math.isclose(td_imh["joint_dfa_accept_rate"], 0.90, abs_tol=1.0e-12)
        assert td_imh["joint_dfa_fallbacks"] == 1
        assert td_imh["joint_dfa_active_modes_total"] == 3
        assert tel_imh.riichi_invalid_worlds == 2
        summ_imh = build_v8_summary_dict(
            {},
            td_imh,
            cfg_imh,
            vgrp_path=Path("vgrp.bin"),
            portfolio_paths=("a.st",),
            infonce_use_physics=False,
            b2_bias=-1.25,
        )
        assert summ_imh["joint_dfa_roots"] == g_cnt
        assert summ_imh["search_proposal_mode"] == "joint_dfa_lpl"
        assert summ_imh["search_resampler"] == "vdc"
        # Non-joint-DFA summary omits joint_dfa_* telemetry cleanly.
        summ_leg = build_v8_summary_dict(
            {},
            V8SearchTelemetry().to_dict(),
            V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st"),
            vgrp_path=Path("vgrp.bin"),
            portfolio_paths=("a.st",),
            infonce_use_physics=False,
            b2_bias=0.0,
        )
        assert "joint_dfa_roots" not in summ_leg

        # 4c) scarcity_seq direct weights + scarcity_seq + InfoNCE + box_split_cube moments!
        cfg_seq_dir = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=k_w,
            proposal_mode="joint_dfa_lpl",
            joint_dfa_mode="scarcity_seq",
        )
        _, _, wt_seq_dir = sample_hard_worlds(
            cfg=cfg_seq_dir,
            mext=_FakeJointDfaMext(),
            sp="SP1",
            telemetry=V8SearchTelemetry(),
            b2_logit_bias=-1.25,
            infonce_score_fn=None,
            infonce_params=None,
            infonce_use_physics=False,
            sharding=None,
            sb_list=sb_list,
            tok_h=tok_h,
            b1_h=b1_h,
            b2_h=b2_h,
            enc_h=None,
            seed_u64=202,
            b2_is_nwm=True,
        )
        assert seen_calls[-1]["b2_is_nwm"] is True and seen_calls[-1]["b2_logit_bias"] == 0.0
        exp_seq_w = np.exp(lw_seq[:, :k_w] - np.max(lw_seq[:, :k_w], axis=1, keepdims=True))
        np.testing.assert_allclose(wt_seq_dir, exp_seq_w, atol=1.0e-12)

        cfg_seq_cube = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=k_w,
            k_prop=k_prop,
            infonce_ckpt="ic.st",
            infonce_temp=1.25,
            proposal_mode="joint_dfa_lpl",
            resampler="box_split_cube",
            joint_dfa_mode="scarcity_seq",
        )

        def _ic_fn(_p: Any, _e: Any, w_pad: np.ndarray, *_r: Any) -> np.ndarray:
            out = np.zeros((int(w_pad.shape[0]), k_prop), dtype=np.float32)
            out[:g_cnt] = ic_sc
            return out

        w_sc, _, wt_sc = sample_hard_worlds(
            cfg=cfg_seq_cube,
            mext=_FakeJointDfaMext(),
            sp="SP2",
            telemetry=V8SearchTelemetry(),
            b2_logit_bias=0.0,
            infonce_score_fn=_ic_fn,
            infonce_params="p",
            infonce_use_physics=True,
            sharding=None,
            sb_list=sb_list,
            tok_h=tok_h,
            b1_h=b1_h,
            b2_h=b2_h,
            enc_h=np.zeros((g_cnt, 39, 8), dtype=np.float32),
            seed_u64=303,
            shortlist_tile_faces=sl_faces,
        )
        assert seen_calls[-1]["K"] == k_prop and seen_calls[-1]["mode"] == "scarcity_seq"
        phi_ref = build_mahjong_compression_features_np(
            w_pool, phys_pool, tok_h, sl_faces, max_features=15
        )
        for g in range(g_cnt):
            comb_lw = lw_seq[g] + ic_sc[g].astype(np.float64) / 1.25
            ex = np.exp(comb_lw - np.max(comb_lw))
            mu_tgt = (ex / np.sum(ex)) @ phi_ref[g]
            for sl_half in (slice(0, k_w // 2), slice(k_w // 2, k_w)):
                idx_h = w_sc[g, sl_half, 0, 0].astype(np.intp)
                mu_h = (2.0 * wt_sc[g, sl_half]) @ phi_ref[g, idx_h]
                assert float(np.max(np.abs(mu_h - mu_tgt))) < 1.0e-11
        assert isinstance(LplCalibrationParams(), LplCalibrationParams)

        # 5) blind_fork_eval._sample_worlds_semi_oracle_chunk under joint_dfa_lpl + box_split_cube.
        from hydra3_v8.blind_fork_eval import _sample_worlds_semi_oracle_chunk

        so_mod = types.SimpleNamespace(
            hero_meta={},
            infonce_jit=None,
            infonce_params=None,
            infonce_use_physics=False,
            sharding=None,
        )
        w_so, wv_so, wt_so, so_st = _sample_worlds_semi_oracle_chunk(
            cfg=V8SearchConfig(
                cand_ckpt="a.st",
                opp_ckpt="b.st",
                k_worlds=k_w,
                k_prop=k_prop,
                proposal_mode="joint_dfa_lpl",
                resampler="box_split_cube",
                joint_dfa_mode="scarcity_imh",
                lpl_calib_json=str(flat_p),
            ),
            mext=_FakeJointDfaMext(),
            sp="SP_SO",
            mod=so_mod,
            b2_bias=-1.0,
            sb_c=sb_list,
            tok_c=tok_h,
            b1_c=b1_h,
            b2_c=b2_h,
            enc_c=None,
            seed_c=404,
            ctm=np.zeros((g_cnt, 34), dtype=np.float32),
            sl_mask=np.zeros((g_cnt, 34), dtype=np.float32),
            sb_sn=None,
            sb_mk=None,
            w_true_c=w_pool[:, 0].copy(),
            phys_true_c=phys_pool[:, 0].copy(),
            wtv_c=np.ones((g_cnt,), dtype=np.uint8),
            mode="tenpai_non_rii",
            shortlist_tile_faces=sl_faces,
        )
        assert w_so.shape == (g_cnt, k_w, 4, 37) and wv_so.shape == (g_cnt, k_w)
        assert wt_so.shape == (g_cnt, k_w) and so_st["n_roots"] == float(g_cnt)
        assert seen_calls[-1]["sp"] == "SP_SO" and seen_calls[-1]["mode"] == "scarcity_imh"
