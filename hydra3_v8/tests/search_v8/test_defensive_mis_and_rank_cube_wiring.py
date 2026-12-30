from __future__ import annotations

from ._common import (
    TOK_MATCH_COL_IS_OORASU,
    TOK_MATCH_ROW,
    Any,
    Path,
    V8SearchConfig,
    V8SearchTelemetry,
    _assert_raises,
    build_arg_parser,
    build_v8_summary_dict,
    math,
    np,
    sample_hard_worlds,
)
from ._helpers_wave66b import _wave66b_sections3_4


def test_wave66b_report6_defensive_mis_and_rank_cube_wiring() -> None:
    """Verify Report #6 defensive_mis (128/32/32 + log_w_mis_f64) and rank_cube (Stage 0 + Stage 2)."""
    from hydra3_v8._runtime import recompress_rank_cube_stage2_survivors_np
    from hydra3_v8.balanced_compress import (
        build_action_diff_compression_features_np,
        compute_compression_ess_stats,
    )
    from hydra3_v8.blind_fork_eval import _sample_worlds_semi_oracle_chunk
    from hydra3_v8.blind_fork_eval import build_arg_parser as build_bfe_parser
    from hydra3_v8.joint_dfa_proposal import (
        load_lpl_calibration_cached,
        resolve_proposal_mode,
        resolve_resampler,
        split_defensive_mis_budget,
    )

    # 1) Budget splitter, mode resolvers, CLI choices, and ADR-V8-KILL-SAFEBAYES guards.
    assert split_defensive_mis_budget(192) == (128, 32, 32)
    for kp in (1, 2, 3, 6, 32, 48, 64, 96, 191, 192):
        ko, kr, kh = split_defensive_mis_budget(kp)
        assert ko + kr + kh == kp
        assert ko >= 1 and kr >= 0 and kh >= 0
        assert 3 * ko >= 2 * kp  # strict >= 2/3 defensive MIS bound
    _assert_raises(ValueError, "k_prop", split_defensive_mis_budget, 0)
    _assert_raises(ValueError, "k_prop", split_defensive_mis_budget, -8)

    assert resolve_proposal_mode("defensive_mis", False) == "defensive_mis"
    assert resolve_proposal_mode("defensive_mis", True) == "defensive_mis"
    assert resolve_resampler("rank_cube", False) == "rank_cube"
    assert resolve_resampler("rank_cube", True) == "rank_cube"

    parser = build_arg_parser()
    args_r6 = parser.parse_args(
        [
            "--cand-ckpt",
            "a.st",
            "--opp-ckpt",
            "b.st",
            "--proposal-mode",
            "defensive_mis",
            "--resampler",
            "rank_cube",
            "--k-worlds",
            "64",
            "--k-prop",
            "192",
            "--seq-halving",
        ]
    )
    cfg_r6 = V8SearchConfig(**vars(args_r6))
    cfg_r6.validate()
    assert cfg_r6.proposal_mode == "defensive_mis" and cfg_r6.resampler == "rank_cube"

    _assert_raises(
        ValueError,
        "ADR-V8-KILL-SAFEBAYES",
        V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            proposal_mode="defensive_mis",
            safebayes_eta=0.25,
        ).validate,
    )
    _assert_raises(
        ValueError,
        "--cube-compress",
        V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            resampler="rank_cube",
            k_worlds=16,
        ).validate,
    )
    _assert_raises(
        ValueError,
        "--cube-compress",
        V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            resampler="rank_cube",
            k_worlds=33,
        ).validate,
    )

    bfe_p = build_bfe_parser()
    for sub_cmd, extra in (
        ("compare", ["--bank", "b.npz", "--cand-ckpt", "a.st"]),
        ("calibrate-sb", ["--bank", "b.npz", "--cand-ckpt", "a.st", "--infonce-ckpt", "ic.st"]),
        ("diagnose-gap", ["--bank", "b.npz", "--cand-ckpt", "a.st"]),
    ):
        ns = bfe_p.parse_args(
            [sub_cmd, *extra, "--proposal-mode", "defensive_mis", "--resampler", "rank_cube"]
        )
        assert ns.proposal_mode == "defensive_mis" and ns.resampler == "rank_cube"

    # 2) Build rich 192-world defensive MIS synthetic pool (G=3, M=4 distinct shortlist faces).
    rng = np.random.default_rng(66026)
    g_cnt, k_prop, k_w = 3, 192, 64
    w_pool = rng.integers(0, 4, size=(g_cnt, k_prop, 4, 37), dtype=np.uint8)
    for k_i in range(k_prop):
        w_pool[:, k_i, 0, 0] = k_i  # unique index tag per world in [0, 191]
    wv_pool = np.ones((g_cnt, k_prop), dtype=np.uint8)
    # Include 2 zero-retry dead-end slots on root 0 with log_w_mis=-inf (Report #6 section 11.3).
    wv_pool[0, 190:] = 0

    lw_mis = rng.normal(0.0, 1.8, size=(g_cnt, k_prop)).astype(np.float64)
    lw_mis[0, 0] = 6.0  # strong heavy-world peak to exercise box-split rank cap!
    lw_mis[0, 190:] = -np.inf
    lw_base = lw_mis - 0.15
    ic_sc = rng.normal(0.0, 0.9, size=(g_cnt, k_prop)).astype(np.float32)

    branch_id = np.zeros((g_cnt, k_prop), dtype=np.uint8)
    branch_id[:, 128:160] = 1
    branch_id[:, 160:192] = 2
    in_e = np.zeros((g_cnt, k_prop), dtype=np.uint8)
    in_e[:, 128:192] = 1
    in_e[0, 190:] = 0
    in_v = np.zeros((g_cnt, k_prop), dtype=np.uint8)
    in_v[:, 160:192] = 1
    in_v[0, 190:] = 0

    sl_faces = np.array([[4, 13, 22, 31], [1, 7, 15, 28], [2, 10, 18, 29]], dtype=np.int32)
    tok_h = np.zeros((g_cnt, 39, 128), dtype=np.uint16)

    def _f32_to_bf16_u16(val: float) -> np.uint16:
        return np.uint16(int(np.asarray(val, dtype=np.float32).view(np.uint32)) >> 16)

    for g in range(g_cnt):
        for s_i, sc_v in enumerate((25000.0, 32000.0, 21000.0, 22000.0)):
            tok_h[g, 34 + s_i, 12] = _f32_to_bf16_u16(sc_v / 100000.0)
        tok_h[g, 35 + (g % 3), 4] = _f32_to_bf16_u16(1.0)
        tok_h[g, 38, 7] = _f32_to_bf16_u16(0.75)
        tok_h[g, 38, 12] = _f32_to_bf16_u16(2.0 / 8.0)
        tok_h[g, 38, 13] = _f32_to_bf16_u16(1.0 / 4.0)
    # Mark root 1 as Oorasu so S4/West cross-stage overlap path also runs in engine test!
    tok_h[1, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU] = _f32_to_bf16_u16(1.0)

    phys_pool = np.zeros((g_cnt, k_prop, 3, 4), dtype=np.uint32)
    for g in range(g_cnt):
        for k_i in range(k_prop):
            if wv_pool[g, k_i] == 0:
                continue
            for o in range(3):
                if rng.random() < 0.25:
                    f_pick = int(sl_faces[g, int(rng.integers(0, 4))])
                    if f_pick < 32:
                        phys_pool[g, k_i, o, 0] |= np.uint32(1 << f_pick)
                        phys_pool[g, k_i, o, 1] |= np.uint32(1 << f_pick)
                    else:
                        phys_pool[g, k_i, o, 2] |= np.uint32(1 << (2 + (f_pick - 32)))
                    phys_pool[g, k_i, o, 2] |= np.uint32(1 << 4)
                    bp_pick = int(rng.choice([240, 480, 960, 2000, 3000]))
                    phys_pool[g, k_i, o, 3] = np.uint32((bp_pick // 10) << 14)

    seen_mis: list[dict[str, Any]] = []

    class _FakeMisMext:
        def sample_defensive_mis_worlds_batch(
            self,
            sp_in: Any,
            sb_in: list[bytes],
            b1_in: np.ndarray | None,
            b2_in: np.ndarray | None,
            sl_in: np.ndarray | None,
            **kw: Any,
        ) -> dict[str, Any]:
            seen_mis.append({"sp": sp_in, "sb": sb_in, "b1": b1_in, "b2": b2_in, "sl": sl_in, **kw})
            kk = int(kw["k_ordinary"]) + int(kw["k_marked_ron"]) + int(kw["k_marked_hv"])
            gn = len(sb_in)
            return {
                "worlds_4x37": w_pool[:gn, :kk].copy(),
                "world_valid": wv_pool[:gn, :kk].copy(),
                "log_w_mis_f64": lw_mis[:gn, :kk].copy(),
                "log_w_base_f64": lw_base[:gn, :kk].copy(),
                "branch_id_u8": branch_id[:gn, :kk].copy(),
                "in_e_u8": in_e[:gn, :kk].copy(),
                "in_v_u8": in_v[:gn, :kk].copy(),
                "p_e_f64": np.full((gn,), 0.12, dtype=np.float64),
                "p_v_f64": np.full((gn,), 0.03, dtype=np.float64),
                "target_seat_i32": np.zeros((gn,), dtype=np.int32),
                "dead_end_count": 2,
                "fallback_count": 0,
                "raw_riichi_invalid": 3,
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_in: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            gn = len(sb_in)
            kk = int(worlds.shape[1])
            if kk == k_prop:
                return phys_pool[:gn, :kk].copy()
            # Map compressed world tags back to source physics for any downstream call.
            out = np.zeros((gn, kk, 3, 4), dtype=np.uint32)
            for gi in range(gn):
                idx_t = worlds[gi, :, 0, 0].astype(np.intp)
                out[gi] = phys_pool[gi, idx_t]
            return out

    sb_list = [f"MIS{i}".encode() for i in range(g_cnt)]
    b1_h = np.full((g_cnt, 4, 37), 0.25, dtype=np.float32)
    b2_h = np.full((g_cnt, 3, 34), 0.1, dtype=np.float32)
    load_lpl_calibration_cached.cache_clear()

    # 2a) Runtime guard inside sample_hard_worlds rejects defensive_mis + safebayes_eta > 0.
    _assert_raises(
        ValueError,
        "ADR-V8-KILL-SAFEBAYES",
        sample_hard_worlds,
        cfg=V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=k_w,
            proposal_mode="defensive_mis",
            safebayes_eta=0.1,
        ),
        mext=_FakeMisMext(),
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
        seed_u64=661,
        shortlist_tile_faces=sl_faces,
    )

    # 2b) sample_hard_worlds with defensive_mis + InfoNCE + rank_cube + stage2_ctx!
    tel_ic = V8SearchTelemetry()
    s2_ctx: dict[str, Any] = {}
    cfg_ic = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        k_prop=k_prop,
        infonce_ckpt="ic.st",
        infonce_temp=1.25,
        proposal_mode="defensive_mis",
        resampler="rank_cube",
    )

    def _ic_fn(_p: Any, _e: Any, w_pad: np.ndarray, *_r: Any) -> np.ndarray:
        out = np.zeros((int(w_pad.shape[0]), k_prop), dtype=np.float32)
        out[:g_cnt] = ic_sc
        return out

    w_rc, wv_rc, wt_rc = sample_hard_worlds(
        cfg=cfg_ic,
        mext=_FakeMisMext(),
        sp="SP_MIS",
        telemetry=tel_ic,
        b2_logit_bias=-1.25,
        infonce_score_fn=_ic_fn,
        infonce_params="ic_p",
        infonce_use_physics=True,
        sharding=None,
        sb_list=sb_list,
        tok_h=tok_h,
        b1_h=b1_h,
        b2_h=b2_h,
        enc_h=np.zeros((g_cnt, 39, 8), dtype=np.float32),
        seed_u64=6601,
        b2_is_nwm=False,
        shortlist_tile_faces=sl_faces,
        rank_cube_stage2_ctx=s2_ctx,
    )
    assert w_rc.shape == (g_cnt, k_w, 4, 37) and wv_rc.shape == (g_cnt, k_w)
    assert wt_rc.shape == (g_cnt, k_w)
    c_mis = seen_mis[-1]
    assert c_mis["k_ordinary"] == 128 and c_mis["k_marked_ron"] == 32 and c_mis["k_marked_hv"] == 32
    assert c_mis["sl"].dtype == np.int32 and c_mis["sl"].shape == (g_cnt, 4)
    assert c_mis["use_a2_mixture"] is True and c_mis["non_riichi_genbutsu"] is True
    assert math.isclose(c_mis["scarcity_delta"], 0.25, abs_tol=1.0e-12)
    assert math.isclose(c_mis["b2_logit_bias"], -1.25, abs_tol=1.0e-12)

    # Exact pathwise preservation of all 3 paired action differences C_{1b}, C_{2b}, C_{3b} (<1e-11)
    # and Stage-0 sharp rank<=4 bound: max_w <= 1/29, ESS_slot >= 29.0!
    _, ctrl_all = build_action_diff_compression_features_np(phys_pool, tok_h, sl_faces)
    for g in range(g_cnt):
        vg = wv_pool[g] > 0
        comb_lw = np.where(vg, lw_mis[g] + ic_sc[g].astype(np.float64) / 1.25, -np.inf)
        mx = float(np.max(comb_lw[vg]))
        ex = np.where(vg, np.exp(np.maximum(comb_lw - mx, -700.0)), 0.0)
        p_g = ex / float(np.sum(ex))

        w_s0 = 2.0 * wt_rc[g, :32]
        idx_s0 = w_rc[g, :32, 0, 0].astype(np.intp)
        assert bool(np.all(wv_pool[g, idx_s0] > 0))  # zero dead-ends selected!
        assert float(np.max(w_s0)) <= 1.0 / 29.0 + 1.0e-12
        ess_s0, ess_h0 = compute_compression_ess_stats(idx_s0, w_s0)
        assert float(ess_s0) >= 29.0 - 1.0e-9
        assert 0.0 < float(ess_h0) <= float(ess_s0) + 1.0e-9
        for c_col in (1, 2, 3):
            diff_exact = float(p_g @ (ctrl_all[g, :, c_col] - ctrl_all[g, :, 0]))
            diff_comp = float(w_s0 @ (ctrl_all[g, idx_s0, c_col] - ctrl_all[g, idx_s0, 0]))
            assert abs(diff_comp - diff_exact) < 1.0e-11

    # Stage-2 survivor re-compression on finalists (1, 2): max_w <= 1/31, ESS_slot >= 31.0!
    surv_cols = np.array([[1, 2], [0, 3], [2, 3]], dtype=np.int32)
    ess_s1, ess_h1 = recompress_rank_cube_stage2_survivors_np(
        s2_ctx, w_rc, wv_rc, wt_rc, survivor_cols=surv_cols
    )
    for g in range(g_cnt):
        assert float(ess_s1[g]) >= 31.0 - 1.0e-9
        assert 0.0 < float(ess_h1[g]) <= float(ess_s1[g]) + 1.0e-9
        w_s1 = 2.0 * wt_rc[g, 32:64]
        idx_s1 = w_rc[g, 32:64, 0, 0].astype(np.intp)
        assert float(np.max(w_s1)) <= 1.0 / 31.0 + 1.0e-12
        assert math.isclose(float(np.sum(wt_rc[g])), 1.0, abs_tol=1.0e-12)
        vg = wv_pool[g] > 0
        comb_lw = np.where(vg, lw_mis[g] + ic_sc[g].astype(np.float64) / 1.25, -np.inf)
        ex = np.where(vg, np.exp(np.maximum(comb_lw - float(np.max(comb_lw[vg])), -700.0)), 0.0)
        p_g = ex / float(np.sum(ex))
        c0, c1 = int(surv_cols[g, 0]), int(surv_cols[g, 1])
        d_ex = float(p_g @ (ctrl_all[g, :, c0] - ctrl_all[g, :, c1]))
        d_cp = float(w_s1 @ (ctrl_all[g, idx_s1, c0] - ctrl_all[g, idx_s1, c1]))
        assert abs(d_cp - d_ex) < 1.0e-11

    # Verify telemetry fields & clean omission on default telemetry!
    td_ic = tel_ic.to_dict()
    assert td_ic["mis_roots"] == g_cnt
    assert td_ic["mis_dead_ends"] == 2
    assert td_ic["mis_in_e_count"] == int(np.sum((wv_pool > 0) & (in_e > 0)))
    assert td_ic["mis_in_v_count"] == int(np.sum((wv_pool > 0) & (in_v > 0)))
    assert td_ic["riichi_invalid_worlds"] == 3
    assert td_ic["cube_ess_roots"] == g_cnt
    assert td_ic["cube_ess_slot"] >= 29.0 - 1.0e-9
    assert 0.0 < td_ic["cube_ess_hidden"] <= td_ic["cube_ess_slot"] + 1.0e-9

    td_empty = V8SearchTelemetry().to_dict()
    assert "mis_roots" not in td_empty and "cube_ess_roots" not in td_empty
    assert "cube_ess_slot" not in td_empty and "cube_ess_hidden" not in td_empty
    summ_r6 = build_v8_summary_dict(
        {},
        td_ic,
        cfg_ic,
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=True,
        b2_bias=-1.25,
    )
    assert summ_r6["search_proposal_mode"] == "defensive_mis"
    assert summ_r6["search_resampler"] == "rank_cube"
    assert summ_r6["search_cube_compress"] is True
    assert summ_r6["mis_roots"] == g_cnt and summ_r6["cube_ess_roots"] == g_cnt

    # 2c) Direct Stage-0 defensive_mis (no InfoNCE, no Cube) forwards exact exp(log_w_mis - max)!
    _, wv_dir, wt_dir = sample_hard_worlds(
        cfg=V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=k_prop,
            proposal_mode="defensive_mis",
        ),
        mext=_FakeMisMext(),
        sp="SP_DIR",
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
        seed_u64=6602,
        b2_is_nwm=True,
        shortlist_tile_faces=sl_faces,
    )
    assert seen_mis[-1]["b2_is_nwm"] is True and seen_mis[-1]["b2_logit_bias"] == 0.0
    assert wt_dir[0, 190] == 0.0 and wt_dir[0, 191] == 0.0 and int(wv_dir[0, 190]) == 0
    for g in range(g_cnt):
        vg = wv_pool[g] > 0
        exp_w = np.where(vg, np.exp(lw_mis[g] - float(np.max(lw_mis[g, vg]))), 0.0)
        np.testing.assert_allclose(wt_dir[g], exp_w, atol=1.0e-12)

    _wave66b_sections3_4(
        _FakeMisMext,
        _sample_worlds_semi_oracle_chunk,
        b1_h,
        b2_h,
        g_cnt,
        k_prop,
        k_w,
        phys_pool,
        sb_list,
        sl_faces,
        tok_h,
        w_pool,
    )
