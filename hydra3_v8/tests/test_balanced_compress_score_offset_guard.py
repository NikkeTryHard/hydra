from __future__ import annotations

try:
    from _balanced_compress_common import np
except ModuleNotFoundError:
    from hydra3_v8.tests._balanced_compress_common import np


def test_wave74c_theorem111_score_offset_mode_deployment_guard() -> None:
    """Lean Theorem #111: legacy `ratio_only` subtracts `log_w_base`; exact/default keeps full."""
    from types import SimpleNamespace

    from hydra3_v8 import _runtime as rt
    from hydra3_v8 import blind_fork_eval as bfe
    from hydra3_v8 import search_v8_tpu as sv8

    assert rt.resolve_infonce_score_offset_mode(None) == ""
    assert rt.resolve_infonce_score_offset_mode({}) == ""
    assert (
        rt.resolve_infonce_score_offset_mode({"score_offset_mode": "  RATIO_ONLY "}) == "ratio_only"
    )
    assert (
        rt.resolve_infonce_score_offset_mode({"score_offset_mode": "log_w_mis_exact"})
        == "log_w_mis_exact"
    )
    assert (
        rt.resolve_infonce_score_offset_mode({"score_offset_mode": "log_w_base_exact"})
        == "log_w_base_exact"
    )
    # DRIFT-W74-1: legacy pre-Wave-74 metadata (absent/empty `score_offset_mode`).
    assert rt.resolve_infonce_score_offset_mode({"proposal_mode": "defensive_mis"}) == "ratio_only"
    assert (
        rt.resolve_infonce_score_offset_mode(
            {"score_offset_mode": "  ", "proposal_mode": "DEFENSIVE_MIS"}
        )
        == "ratio_only"
    )
    assert (
        rt.resolve_infonce_score_offset_mode(
            {"proposal_mode": "joint_dfa_lpl", "joint_dfa_mode": "scarcity_seq"}
        )
        == "ratio_only"
    )
    assert (
        rt.resolve_infonce_score_offset_mode(
            {"proposal_mode": "joint_dfa_lpl", "joint_dfa_mode": "scarcity_imh"}
        )
        == ""
    )
    assert rt.resolve_infonce_score_offset_mode({"proposal_mode": "legacy"}) == ""
    assert rt.resolve_infonce_score_offset_mode({"proposal_mode": "constructive"}) == ""
    assert (
        rt.resolve_infonce_score_offset_mode(
            {"score_offset_mode": "log_w_mis_exact", "proposal_mode": "defensive_mis"}
        )
        == "log_w_mis_exact"
    )
    assert (
        rt.resolve_infonce_score_offset_mode(
            {
                "score_offset_mode": "log_w_base_exact",
                "proposal_mode": "joint_dfa_lpl",
                "joint_dfa_mode": "scarcity_seq",
            }
        )
        == "log_w_base_exact"
    )

    rng = np.random.default_rng(7411)
    g_sz, k_prop = 2, 192
    worlds = np.zeros((g_sz, k_prop, 4, 37), dtype=np.uint8)
    for k in range(k_prop):
        worlds[:, k, 0, 0] = k
    wv = np.ones((g_sz, k_prop), dtype=np.uint8)
    wv[0, -2:] = 0  # dead-end worlds to guard against (-inf) - (-inf) NaN
    lw_base = rng.standard_normal((g_sz, k_prop)) * 0.9
    lw_ratio = rng.standard_normal((g_sz, k_prop)) * 0.5
    lw_mis = lw_base + lw_ratio
    lw_base[0, -2:] = -np.inf
    lw_mis[0, -2:] = -np.inf
    ic_sc = rng.standard_normal((g_sz, k_prop)).astype(np.float32) * 0.7
    phys = np.zeros((g_sz, k_prop, 3, 4), dtype=np.uint32)
    tok = np.zeros((g_sz, 39, 128), dtype=np.float32)
    sl = np.array([[4, 10, 22, 33], [1, 7, 15, 29]], dtype=np.int32)
    b1 = np.full((g_sz, 4, 37), 0.25, dtype=np.float32)
    b2 = np.full((g_sz, 3, 34), 0.1, dtype=np.float32)
    sb_list = [b"M0", b"M1"]

    class _FakeMisSeqMext:
        def sample_defensive_mis_worlds_batch(
            self, _sp: object, sb_in: list[bytes], *_a: object, **kw: object
        ) -> dict[str, object]:
            gn = len(sb_in)
            kk = int(kw["k_ordinary"]) + int(kw["k_marked_ron"]) + int(kw["k_marked_hv"])  # type: ignore[arg-type]
            return {
                "worlds_4x37": worlds[:gn, :kk].copy(),
                "world_valid": wv[:gn, :kk].copy(),
                "log_w_mis_f64": lw_mis[:gn, :kk].copy(),
                "log_w_base_f64": lw_base[:gn, :kk].copy(),
                "branch_id_u8": np.zeros((gn, kk), dtype=np.uint8),
                "in_e_u8": np.zeros((gn, kk), dtype=np.uint8),
                "in_v_u8": np.zeros((gn, kk), dtype=np.uint8),
                "p_e_f64": np.full((gn,), 0.1, dtype=np.float64),
                "p_v_f64": np.full((gn,), 0.05, dtype=np.float64),
                "target_seat_i32": np.zeros((gn,), dtype=np.int32),
                "dead_end_count": 2,
                "fallback_count": 0,
                "raw_riichi_invalid": 0,
            }

        def sample_joint_dfa_worlds_batch(
            self, _sp: object, sb_in: list[bytes], *_a: object, **kw: object
        ) -> dict[str, object]:
            gn = len(sb_in)
            kk = int(kw["K"])  # type: ignore[arg-type]
            return {
                "worlds_4x37": worlds[:gn, :kk].copy(),
                "world_valid": wv[:gn, :kk].copy(),
                "log_weight_f64": lw_base[:gn, :kk].copy(),
                "accept_rate_f64": np.ones((gn,), dtype=np.float64),
                "fallback_count": 0,
                "active_modes_total": 0,
                "raw_riichi_invalid": 0,
            }

        def compute_world_physics_batch(
            self, _sp: object, sb_in: list[bytes], w_in: np.ndarray, *_a: object
        ) -> np.ndarray:
            return phys[: len(sb_in), : int(w_in.shape[1])].copy()

    def _ic_fn(_p: object, _e: object, w_pad: np.ndarray, *_r: object) -> np.ndarray:
        out = np.zeros((int(w_pad.shape[0]), k_prop), dtype=np.float32)
        out[:g_sz] = ic_sc
        return out

    temp = 1.25
    exp_full_mis = np.where(wv > 0, ic_sc.astype(np.float64) / temp + lw_mis, -np.inf)
    exp_ratio_only_mis = np.where(wv > 0, ic_sc.astype(np.float64) / temp + lw_ratio, -np.inf)
    exp_full_seq = np.where(wv > 0, ic_sc.astype(np.float64) / temp + lw_base, -np.inf)
    exp_ratio_only_seq = np.where(wv > 0, ic_sc.astype(np.float64) / temp, -np.inf)

    def _softmax_expected(lw_mat: np.ndarray) -> np.ndarray:
        p, _, _ = rt._softmax_valid_p_norm_np(wv, lw_mat, 1.0)
        return p

    # Capture exact lw_final via stage2_ctx_out["p_norm"] under rank_cube!
    for meta, exp_lw in (
        ({"score_offset_mode": "ratio_only"}, exp_ratio_only_mis),
        ({"proposal_mode": "defensive_mis"}, exp_ratio_only_mis),
        ({"score_offset_mode": "log_w_mis_exact"}, exp_full_mis),
        ({"score_offset_mode": "log_w_mis_exact", "proposal_mode": "defensive_mis"}, exp_full_mis),
        ({"proposal_mode": "legacy"}, exp_full_mis),
        ({}, exp_full_mis),
        (None, exp_full_mis),
    ):
        s2_c: dict[str, object] = {}
        cfg_mis = sv8.V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=64,
            k_prop=k_prop,
            infonce_ckpt="ic.st",
            infonce_temp=temp,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
        )
        rt.sample_hard_worlds(
            cfg=cfg_mis,
            mext=_FakeMisSeqMext(),
            sp="SP",
            telemetry=sv8.V8SearchTelemetry(),
            b2_logit_bias=0.0,
            infonce_score_fn=_ic_fn,
            infonce_params="P",
            infonce_use_physics=False,
            sharding=None,
            sb_list=sb_list,
            tok_h=tok,
            b1_h=b1,
            b2_h=b2,
            enc_h=np.zeros((g_sz, 39, 8), dtype=np.float32),
            seed_u64=7412,
            shortlist_tile_faces=sl,
            rank_cube_stage2_ctx=s2_c,
            infonce_meta=meta,
        )
        p_got = np.asarray(s2_c["p_norm"], dtype=np.float64)
        assert bool(np.all(np.isfinite(p_got)))
        assert np.allclose(p_got, _softmax_expected(exp_lw), atol=1.0e-12)

    # use_ic=False ignores ratio_only and keeps full lw_mis!
    s2_noic: dict[str, object] = {}
    rt.sample_hard_worlds(
        cfg=sv8.V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=64,
            k_prop=k_prop,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
        ),
        mext=_FakeMisSeqMext(),
        sp="SP",
        telemetry=sv8.V8SearchTelemetry(),
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=sb_list,
        tok_h=tok,
        b1_h=b1,
        b2_h=b2,
        enc_h=None,
        seed_u64=7413,
        shortlist_tile_faces=sl,
        rank_cube_stage2_ctx=s2_noic,
        infonce_meta={"score_offset_mode": "ratio_only"},
    )
    assert np.allclose(
        np.asarray(s2_noic["p_norm"], dtype=np.float64),
        _softmax_expected(np.where(wv > 0, lw_mis, -np.inf)),
        atol=1.0e-12,
    )

    # scarcity_seq: log_w_base_exact & default keep log_weight_f64; ratio_only avoids double-count.
    for meta, exp_lw in (
        ({"score_offset_mode": "log_w_base_exact"}, exp_full_seq),
        (
            {
                "score_offset_mode": "log_w_base_exact",
                "proposal_mode": "joint_dfa_lpl",
                "joint_dfa_mode": "scarcity_seq",
            },
            exp_full_seq,
        ),
        (None, exp_full_seq),
        ({"score_offset_mode": "ratio_only"}, exp_ratio_only_seq),
        ({"proposal_mode": "joint_dfa_lpl", "joint_dfa_mode": "scarcity_seq"}, exp_ratio_only_seq),
    ):
        s2_sq: dict[str, object] = {}
        cfg_sq = sv8.V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=64,
            k_prop=k_prop,
            infonce_ckpt="ic.st",
            infonce_temp=temp,
            proposal_mode="joint_dfa_lpl",
            joint_dfa_mode="scarcity_seq",
            resampler="rank_cube",
        )
        rt.sample_hard_worlds(
            cfg=cfg_sq,
            mext=_FakeMisSeqMext(),
            sp="SP",
            telemetry=sv8.V8SearchTelemetry(),
            b2_logit_bias=0.0,
            infonce_score_fn=_ic_fn,
            infonce_params="P",
            infonce_use_physics=False,
            sharding=None,
            sb_list=sb_list,
            tok_h=tok,
            b1_h=b1,
            b2_h=b2,
            enc_h=np.zeros((g_sz, 39, 8), dtype=np.float32),
            seed_u64=7414,
            shortlist_tile_faces=sl,
            rank_cube_stage2_ctx=s2_sq,
            infonce_meta=meta,
        )
        assert np.allclose(
            np.asarray(s2_sq["p_norm"], dtype=np.float64), _softmax_expected(exp_lw), atol=1.0e-12
        )

    # blind_fork_eval._sample_worlds_semi_oracle_chunk matches the exact same ratio_only guard!
    seen_lw_bfe: list[np.ndarray] = []
    orig_cc = rt.cube_compress_two_stage_packed_np

    def _spy_cc_lw(
        w_r: np.ndarray, wv_r: np.ndarray, lw_f: np.ndarray, *a: object, **kw: object
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        seen_lw_bfe.append(np.asarray(lw_f, dtype=np.float64).copy())
        return orig_cc(w_r, wv_r, lw_f, *a, **kw)  # type: ignore[arg-type]

    rt.cube_compress_two_stage_packed_np = _spy_cc_lw  # type: ignore[assignment]
    try:
        for meta, exp_lw in (
            ({"score_offset_mode": "ratio_only"}, exp_ratio_only_mis),
            ({"proposal_mode": "defensive_mis"}, exp_ratio_only_mis),
            ({"score_offset_mode": "log_w_mis_exact"}, exp_full_mis),
        ):
            seen_lw_bfe.clear()
            bfe._sample_worlds_semi_oracle_chunk(
                cfg=sv8.V8SearchConfig(
                    cand_ckpt="a.st",
                    opp_ckpt="b.st",
                    k_worlds=64,
                    k_prop=k_prop,
                    infonce_ckpt="ic.st",
                    infonce_temp=temp,
                    proposal_mode="defensive_mis",
                    resampler="rank_cube",
                ),
                mext=_FakeMisSeqMext(),
                sp="SP",
                mod=SimpleNamespace(
                    hero_meta={},
                    infonce_meta=meta,
                    infonce_jit=_ic_fn,
                    infonce_params="P",
                    infonce_use_physics=False,
                    sharding=None,
                ),
                b2_bias=0.0,
                sb_c=sb_list,
                tok_c=tok,
                b1_c=b1,
                b2_c=b2,
                enc_c=np.zeros((g_sz, 39, 8), dtype=np.float32),
                seed_c=7415,
                ctm=np.zeros((g_sz, 34), dtype=np.uint8),
                sl_mask=np.zeros((g_sz, 34), dtype=np.uint8),
                sb_sn=None,
                sb_mk=None,
                w_true_c=worlds[:, 0].copy(),
                phys_true_c=phys[:, 0].copy(),
                wtv_c=np.ones((g_sz,), dtype=np.uint8),
                mode="tenpai_non_rii",
                shortlist_tile_faces=sl,
            )
            assert len(seen_lw_bfe) == 1
            assert np.allclose(
                _softmax_expected(seen_lw_bfe[0]), _softmax_expected(exp_lw), atol=1.0e-12
            )
    finally:
        rt.cube_compress_two_stage_packed_np = orig_cc  # type: ignore[assignment]
