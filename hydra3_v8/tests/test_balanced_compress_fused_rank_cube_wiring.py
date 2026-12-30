from __future__ import annotations

try:
    from _balanced_compress_common import (
        _make_wave148f_mahjong_fixture,
        compute_compression_ess_stats,
        compute_per_action_settlement_control_np,
        np,
        pytest,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._balanced_compress_common import (
        _make_wave148f_mahjong_fixture,
        compute_compression_ess_stats,
        compute_per_action_settlement_control_np,
        np,
        pytest,
    )


def test_wave148f_fused_rank_cube_runtime_wiring_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Wave-148F Stage-0/Stage-2 thin Python glue contract, telemetry, CV, and fallbacks."""
    from types import SimpleNamespace

    import hydra3_v8._runtime as rt
    import hydra3_v8.search_v8_tpu as sv8

    monkeypatch.delenv("HYDRA3_DISABLE_CPP_RANK_CUBE", raising=False)
    fx = _make_wave148f_mahjong_fixture(g_sz=8, k_prop=64, seed=14802)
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

    s0_calls: list[dict[str, object]] = []
    s2_calls: list[dict[str, object]] = []

    class _MockFusedMext:
        def rank_cube_action_diff_stage0_batch(
            self,
            w_raw: np.ndarray,
            wv_raw: np.ndarray,
            lw_final: np.ndarray,
            phys_u32: np.ndarray,
            tok_h: np.ndarray,
            sl_f: np.ndarray,
            payoff: np.ndarray,
            k0: int,
            k1: int,
            seed: int,
            *,
            has_non_discard: np.ndarray | None = None,
            root_uids: np.ndarray | None = None,
            temp: float = 1.0,
            tol: float = 1.0e-12,
            prefix_k: int = 16,
            rank_cap_mode: bool = True,
            stage0_only: bool = True,
            return_idx: bool = False,
            num_threads: int = 0,
        ) -> dict[str, np.ndarray]:
            s0_calls.append(
                {
                    "w_raw": w_raw,
                    "wv_raw": wv_raw,
                    "lw_final": lw_final,
                    "phys_u32": phys_u32,
                    "tok_h": tok_h,
                    "sl_faces": sl_f,
                    "payoff": payoff,
                    "k0": k0,
                    "k1": k1,
                    "seed": seed,
                    "has_non_discard": has_non_discard,
                    "root_uids": root_uids,
                    "temp": temp,
                    "tol": tol,
                    "prefix_k": prefix_k,
                    "rank_cap_mode": rank_cap_mode,
                    "stage0_only": stage0_only,
                    "return_idx": return_idx,
                    "num_threads": num_threads,
                }
            )
            g_n, k_p = int(w_raw.shape[0]), int(w_raw.shape[1])
            m_s = int(sl_f.shape[1])
            p_n, hm, _ = rt._softmax_valid_p_norm_np(wv_raw, lw_final, temp)
            ctrl_a = compute_per_action_settlement_control_np(phys_u32, tok_h, sl_f, payoff=payoff)
            tot = k0 + k1
            idx_a = np.broadcast_to(np.arange(tot, dtype=np.int32) % k_p, (g_n, tot)).copy()
            wt_a = np.where(
                hm[:, None], np.full((g_n, tot), 1.0 / float(tot), dtype=np.float64), 0.0
            )
            g_ar = np.arange(g_n, dtype=np.intp)[:, None]
            w_o = np.ascontiguousarray(w_raw[g_ar, idx_a], dtype=np.uint8)
            wv_o = np.ascontiguousarray((wv_raw[g_ar, idx_a] > 0) & (wt_a > 0.0), dtype=np.uint8)
            w_o[~hm] = 0
            wv_o[~hm] = 0
            es0, eh0 = compute_compression_ess_stats(idx_a[:, :k0], 2.0 * wt_a[:, :k0])
            ess_f = np.where(hm, 0.5, 0.0).astype(np.float64)
            out: dict[str, np.ndarray] = {
                "worlds": w_o,
                "wv": wv_o,
                "weights": np.ascontiguousarray(wt_a, dtype=np.float64),
                "p_norm": np.ascontiguousarray(p_n, dtype=np.float64),
                "ctrl_all": np.ascontiguousarray(ctrl_a, dtype=np.float64).reshape(g_n, k_p, m_s),
                "ess_frac": ess_f,
                "ess_slot0": es0,
                "ess_hid0": eh0,
            }
            if return_idx:
                out["idx"] = idx_a
            return out

        def rank_cube_recompress_stage2_batch(
            self,
            w_raw: np.ndarray,
            wv_raw: np.ndarray,
            p_norm: np.ndarray,
            ctrl_all: np.ndarray,
            global_roots: np.ndarray,
            local_roots: np.ndarray,
            surv_cols: np.ndarray,
            worlds_inout: np.ndarray,
            wv_inout: np.ndarray,
            weights_inout: np.ndarray,
            k0: int,
            k1: int,
            *,
            root_seeds: np.ndarray | None = None,
            seed: int = 0,
            valid_mask: np.ndarray | None = None,
            tol: float = 1.0e-12,
            return_idx1: bool = False,
            num_threads: int = 0,
        ) -> dict[str, np.ndarray]:
            s2_calls.append(
                {
                    "w_raw": w_raw,
                    "wv_raw": wv_raw,
                    "p_norm": p_norm,
                    "ctrl_all": ctrl_all,
                    "global_roots": global_roots.copy(),
                    "local_roots": local_roots.copy(),
                    "surv_cols": surv_cols.copy(),
                    "k0": k0,
                    "k1": k1,
                    "root_seeds": None if root_seeds is None else root_seeds.copy(),
                    "seed": seed,
                    "valid_mask": valid_mask,
                    "tol": tol,
                    "return_idx1": return_idx1,
                    "num_threads": num_threads,
                }
            )
            n_sel = int(global_roots.shape[0])
            k_p = int(w_raw.shape[1])
            idx1 = np.empty((n_sel, k1), dtype=np.int32)
            es1 = np.zeros((n_sel,), dtype=np.float64)
            eh1 = np.zeros((n_sel,), dtype=np.float64)
            for i in range(n_sel):
                gi = int(global_roots[i])
                li = int(local_roots[i])
                has_p = bool(np.sum(p_norm[li]) > 0.0)
                if not has_p:
                    worlds_inout[gi, k0 : k0 + k1] = 0
                    wv_inout[gi, k0 : k0 + k1] = 0
                    weights_inout[gi, k0 : k0 + k1] = 0.0
                    idx1[i] = 0
                else:
                    row_i = (np.arange(k1, dtype=np.int32) + li) % k_p
                    idx1[i] = row_i
                    worlds_inout[gi, k0 : k0 + k1] = w_raw[li, row_i]
                    weights_inout[gi, k0 : k0 + k1] = 0.5 / float(k1)
                    wv_inout[gi, k0 : k0 + k1] = (wv_raw[li, row_i] > 0).astype(np.uint8)
                    es1[i] = float(k1)
                    eh1[i] = float(k1)
            res: dict[str, np.ndarray] = {"ess_slot1": es1, "ess_hid1": eh1}
            if return_idx1:
                res["idx1"] = idx1
            return res

        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: object, sb_list: list[bytes], *_a: object, **kw: object
        ) -> dict[str, object]:
            gn = len(sb_list)
            kk = int(kw["K"])  # type: ignore[arg-type]
            return {
                "worlds_4x37": worlds[:gn, :kk].copy(),
                "world_valid": wv[:gn, :kk].copy(),
                "log_lik_delta": lw[:gn, :kk].copy(),
            }

        def compute_world_physics_batch(
            self, _sp: object, sb_list: list[bytes], w_in: np.ndarray, *_a: object
        ) -> np.ndarray:
            return phys[: len(sb_list), : int(w_in.shape[1])].copy()

    mock_mext = _MockFusedMext()
    assert rt._mext_has_fused_rank_cube(mock_mext)
    assert rt._mext_has_fused_rank_cube_stage2(mock_mext)
    assert not rt._mext_has_fused_rank_cube(None)
    assert not rt._mext_has_fused_rank_cube(SimpleNamespace())

    # 1. Stage-0 fused call with residual_cv=True, stage0_only=True, root_uids, has_non_discard.
    s2_ctx: dict[str, object] = {}
    cv_ctx: dict[str, object] = {}
    tel = sv8.V8SearchTelemetry()
    seed_u64 = 0x148F001122334455
    pay_custom = np.array([1.2, 0.5, -0.1, -1.6], dtype=np.float32)
    w_o, wv_o, wt_o, ess_o = rt.cube_compress_two_stage_packed_np(
        worlds,
        wv,
        lw,
        phys,
        tok,
        k_w=32,
        seed_u64=seed_u64,
        temp=0.9,
        shortlist_tile_faces=sl_faces,
        shortlist_has_non_discard=hnd,
        rank_cap_mode=True,
        use_action_diff_features=True,
        payoff=pay_custom,
        telemetry=tel,
        stage2_ctx_out=s2_ctx,
        residual_cv_ctx_out=cv_ctx,
        stage0_only=True,
        root_uids=root_uids,
        mext=mock_mext,
    )
    assert len(s0_calls) == 1
    c0 = s0_calls[0]
    assert c0["seed"] == ((seed_u64 ^ 0x43554245) & ((1 << 64) - 1))
    assert c0["k0"] == 16 and c0["k1"] == 16
    assert c0["return_idx"] is True and c0["stage0_only"] is True
    assert c0["rank_cap_mode"] is True and c0["temp"] == 0.9
    assert np.asarray(c0["has_non_discard"]).dtype == np.uint8
    assert np.array_equal(np.asarray(c0["has_non_discard"]), hnd.astype(np.uint8))
    assert np.array_equal(np.asarray(c0["root_uids"]), root_uids)
    assert ess_o.dtype == np.float32 and ess_o.shape == (8,)
    assert w_o.shape == (8, 32, 4, 37) and wv_o.shape == (8, 32) and wt_o.shape == (8, 32)
    assert tel.cube_ess_roots == 6  # 2 invalid roots excluded
    assert s2_ctx["mext"] is mock_mext
    assert s2_ctx["stage1_deferred"] is True and "phi_stage1" not in s2_ctx
    assert "ctrl_bank_mean" in cv_ctx and "ctrl_sel" in cv_ctx

    # 2. Deferred Stage-1 materialization works lazily on Stage-0 fast-path s2_ctx (incl. mixed root 2).
    w_def, wv_def, wt_def = w_o.copy(), wv_o.copy(), wt_o.copy()
    es_d, eh_d = rt.complete_deferred_rank_cube_stage1_np(
        s2_ctx, w_def, wv_def, wt_def, global_roots=[2, 5], local_roots=[2, 5]
    )
    assert es_d.shape == (2,) and eh_d.shape == (2,)
    assert bool(np.all(es_d > 0.0))
    ctrl_all_ref = np.asarray(s2_ctx["ctrl_all"], dtype=np.float64)
    p_norm_ref = np.asarray(s2_ctx["p_norm"], dtype=np.float64)
    w_s1_r2 = 2.0 * wt_def[2, 16:32]
    idx_s1_r2 = w_def[2, 16:32, 0, 0].astype(np.intp)
    assert (
        abs(
            float(w_s1_r2 @ (-ctrl_all_ref[2, idx_s1_r2, 0]))
            - float(p_norm_ref[2] @ (-ctrl_all_ref[2, :, 0]))
        )
        < 1.0e-11
    )

    # 3. Stage-2 fused recompression picks up mext from s2_ctx, supports (surv, h_cands, desc_hard) & CV.
    aligned = rt.align_residual_cv_to_candidates_np(cv_ctx, desc_hard, h_cands)
    assert aligned is not None
    _, cv_sel_list = aligned
    ctrl_sel = np.asarray(cv_ctx["ctrl_sel"], dtype=np.float64).copy()
    surv = [np.array([0, 1], dtype=np.int32) for _ in range(8)]
    es1, eh1 = rt.recompress_rank_cube_stage2_survivors_np(
        s2_ctx,
        w_o,
        wv_o,
        wt_o,
        global_roots=[0, 2, 6],
        local_roots=[0, 2, 6],
        surv=surv,
        h_cands=h_cands,
        desc_hard=desc_hard,
        ctrl_sel=ctrl_sel,
        cv_sel_list=cv_sel_list,
    )
    assert len(s2_calls) == 1
    c2 = s2_calls[0]
    assert c2["return_idx1"] is True
    assert np.array_equal(np.asarray(c2["global_roots"]), np.array([0, 2, 6], dtype=np.int32))
    assert np.array_equal(np.asarray(c2["surv_cols"]), np.array([[0, 1], [0, 1], [0, 1]]))
    assert c2["root_seeds"] is not None
    # Root 6 == g_sz - 2 is the all-invalid wv==0 root -> 0.0 ESS and zeroed Stage-1 CV slices.
    assert es1.tolist() == [16.0, 16.0, 0.0] and eh1.tolist() == [16.0, 16.0, 0.0]
    assert bool(np.all(ctrl_sel[6, 16:32] == 0.0))
    assert bool(np.all(cv_sel_list[6][:, 16:32] == 0.0))
    # Calling Stage-2 without ctrl_sel / cv_sel_list passes return_idx1=False.
    rt.recompress_rank_cube_stage2_survivors_np(
        s2_ctx,
        w_o,
        wv_o,
        wt_o,
        global_roots=[1],
        local_roots=[1],
        survivor_cols=np.array([[1, 2]], dtype=np.int32),
    )
    assert len(s2_calls) == 2 and s2_calls[1]["return_idx1"] is False

    # 4. sample_hard_worlds threads mext -> cube_compress on BOTH InfoNCE and non-InfoNCE branches.
    s0_calls.clear()
    cfg_noic = sv8.V8SearchConfig(
        cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=32, k_prop=64, resampler="rank_cube"
    )
    rt.sample_hard_worlds(
        cfg=cfg_noic,
        mext=mock_mext,
        sp=SimpleNamespace(num_slots=2),
        telemetry=sv8.V8SearchTelemetry(),
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[f"R{i}".encode() for i in range(4)],
        tok_h=tok[:4],
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=14803,
        shortlist_tile_faces=sl_faces[:4],
    )
    assert len(s0_calls) == 1 and s0_calls[0]["return_idx"] is False
    cfg_ic = sv8.V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=32,
        k_prop=64,
        resampler="rank_cube",
        infonce_ckpt="ic.st",
    )
    rt.sample_hard_worlds(
        cfg=cfg_ic,
        mext=mock_mext,
        sp=SimpleNamespace(num_slots=2),
        telemetry=sv8.V8SearchTelemetry(),
        b2_logit_bias=0.0,
        infonce_score_fn=lambda _p, _e, w_in, *_a: np.zeros(w_in.shape[:2], dtype=np.float32),
        infonce_params="P",
        infonce_use_physics=False,
        sharding=None,
        sb_list=[f"R{i}".encode() for i in range(4)],
        tok_h=tok[:4],
        b1_h=None,
        b2_h=None,
        enc_h=np.zeros((4, 39, 8), dtype=np.float32),
        seed_u64=14804,
        shortlist_tile_faces=sl_faces[:4],
    )
    assert len(s0_calls) == 2

    # 5. Fallback gates: mock MUST NOT be called on ineligible inputs or when disabled.
    s0_calls.clear()
    s2_calls.clear()
    # (a) mext=None
    rt.cube_compress_two_stage_packed_np(
        worlds[:2],
        wv[:2],
        lw[:2],
        phys[:2],
        tok[:2],
        32,
        14805,
        shortlist_tile_faces=sl_faces[:2],
        rank_cap_mode=True,
        use_action_diff_features=True,
    )
    # (b) HYDRA3_DISABLE_CPP_RANK_CUBE=1
    with monkeypatch.context() as mp_dis:
        mp_dis.setenv("HYDRA3_DISABLE_CPP_RANK_CUBE", "1")
        rt.cube_compress_two_stage_packed_np(
            worlds[:2],
            wv[:2],
            lw[:2],
            phys[:2],
            tok[:2],
            32,
            14806,
            shortlist_tile_faces=sl_faces[:2],
            rank_cap_mode=True,
            use_action_diff_features=True,
            mext=mock_mext,
        )
        rt.recompress_rank_cube_stage2_survivors_np(
            s2_ctx,
            w_o,
            wv_o,
            wt_o,
            global_roots=[0],
            local_roots=[0],
            survivor_cols=np.array([[0, 1]], dtype=np.int32),
        )
    # (c) use_action_diff_features=False (box_split_cube)
    rt.cube_compress_two_stage_packed_np(
        worlds[:2],
        wv[:2],
        lw[:2],
        phys[:2],
        tok[:2],
        32,
        14807,
        shortlist_tile_faces=sl_faces[:2],
        rank_cap_mode=False,
        use_action_diff_features=False,
        mext=mock_mext,
    )
    # (d) float32 tok_h (not uint16 bf16 bits)
    rt.cube_compress_two_stage_packed_np(
        worlds[:2],
        wv[:2],
        lw[:2],
        phys[:2],
        np.zeros((2, 39, 128), dtype=np.float32),
        32,
        14808,
        shortlist_tile_faces=sl_faces[:2],
        rank_cap_mode=True,
        use_action_diff_features=True,
        mext=mock_mext,
    )
    # (e) Stage-2 non-contiguous weights array must fall back without mutating a temporary copy.
    wt_nc = np.asfortranarray(wt_o)
    rt.recompress_rank_cube_stage2_survivors_np(
        s2_ctx,
        w_o,
        wv_o,
        wt_nc,
        global_roots=[0],
        local_roots=[0],
        survivor_cols=np.array([[0, 1]], dtype=np.int32),
    )
    assert not s0_calls
    assert not s2_calls
